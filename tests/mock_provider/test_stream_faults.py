"""Streaming faults: slow first token, delays between chunks, a cut mid-stream."""

import asyncio
import time
from collections.abc import AsyncIterator
from itertools import pairwise

import httpx2
import pytest
from fastapi import FastAPI

from mock_provider.app import create_app
from mock_provider.faults import FaultConfig, StreamPacing, stream_pacing
from mock_provider.sse import InjectedStreamCut, StreamStats, sse_stream

# asyncio fires a timer once "now + clock resolution" passes its deadline, so a sleep can
# end up to one clock tick early: 15.6 ms on Windows. Lower bounds on real elapsed time
# allow for that; upper bounds stay strict.
TIMER_SLACK = 0.02

BODY = {"model": "mock-small", "messages": [{"role": "user", "content": "one two"}]}
STREAM = {**BODY, "stream": True}
# role, "Mock", " reply", " to:", " one", " two", finish, [DONE]
EVENTS_IN_STREAM = 8


class RecordingSleep:
    def __init__(self) -> None:
        self.delays: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.delays.append(seconds)


@pytest.fixture
def sleeper() -> RecordingSleep:
    return RecordingSleep()


@pytest.fixture
def mock_app(sleeper: RecordingSleep) -> FastAPI:
    return create_app(sleep=sleeper)


@pytest.fixture
async def mock_client(mock_app: FastAPI) -> AsyncIterator[httpx2.AsyncClient]:
    transport = httpx2.ASGITransport(app=mock_app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://mock") as client:
        yield client


@pytest.fixture
async def live(live_url: str) -> AsyncIterator[httpx2.AsyncClient]:
    async with httpx2.AsyncClient(base_url=live_url, timeout=5) as client:
        await client.delete("/_mock/stats")
        yield client


async def stats(client: httpx2.AsyncClient) -> dict[str, int]:
    result: dict[str, int] = (await client.get("/_mock/stats")).json()
    return result


async def read_stream(
    client: httpx2.AsyncClient, headers: dict[str, str]
) -> tuple[list[str], list[float]]:
    """Read a stream over real HTTP, noting when each event arrived (seconds from start)."""
    events: list[str] = []
    arrivals: list[float] = []
    start = time.perf_counter()
    async with client.stream("POST", "/v1/chat/completions", json=STREAM, headers=headers) as r:
        assert r.status_code == 200
        async for line in r.aiter_lines():
            if line.startswith("data: "):
                events.append(line.removeprefix("data: "))
                arrivals.append(time.perf_counter() - start)
    return events, arrivals


# --- over real HTTP: what a streaming client actually experiences --------------------


async def test_slow_first_token(live: httpx2.AsyncClient) -> None:
    events, arrivals = await read_stream(live, {"X-Mock-TTFT-Ms": "300"})

    assert events[-1] == "[DONE]"
    assert arrivals[0] >= 0.3 - TIMER_SLACK  # the first event waited...
    assert arrivals[-1] - arrivals[0] < 0.2  # ...the rest came right after


async def test_chunk_delay_spaces_out_every_event(live: httpx2.AsyncClient) -> None:
    events, arrivals = await read_stream(live, {"X-Mock-Chunk-Delay-Ms": "60"})

    gaps = [later - earlier for earlier, later in pairwise(arrivals)]
    assert len(events) == EVENTS_IN_STREAM
    # Single gaps wobble by a timer tick (~15 ms on Windows) and are measured on the
    # receiving side, so check the total spread, and that no two events came bunched.
    assert arrivals[-1] - arrivals[0] >= 0.8 * 0.06 * (EVENTS_IN_STREAM - 1), gaps
    assert min(gaps) >= 0.03, gaps


async def test_cut_after_n_chunks_drops_the_connection(live: httpx2.AsyncClient) -> None:
    events: list[str] = []
    with pytest.raises(httpx2.RemoteProtocolError):
        async with live.stream(
            "POST", "/v1/chat/completions", json=STREAM, headers={"X-Mock-Cut-After-Chunks": "3"}
        ) as response:
            assert response.status_code == 200  # the stream started fine...
            async for line in response.aiter_lines():
                if line.startswith("data: "):
                    events.append(line)

    assert len(events) == 3  # ...and broke after exactly three events, without [DONE]
    assert "[DONE]" not in "".join(events)
    assert (await stats(live))["cut"] == 1


async def test_client_disconnect_cancels_the_stream(live: httpx2.AsyncClient) -> None:
    """A client that walks away mid-stream makes the server cancel the generator."""
    async with live.stream(
        "POST", "/v1/chat/completions", json=STREAM, headers={"X-Mock-Chunk-Delay-Ms": "200"}
    ) as response:
        async for line in response.aiter_lines():
            if line.startswith("data: "):
                break  # got the first event; leaving the block closes the connection

    deadline = time.monotonic() + 3
    while (await stats(live))["cancelled"] == 0:
        assert time.monotonic() < deadline, "the stream was never cancelled"
        await asyncio.sleep(0.05)
    seen = await stats(live)
    assert (seen["started"], seen["completed"], seen["cut"], seen["cancelled"]) == (1, 0, 0, 1)
    assert seen["events"] < EVENTS_IN_STREAM


async def test_completed_stream_is_counted(live: httpx2.AsyncClient) -> None:
    await read_stream(live, {})

    assert await stats(live) == {
        "requests": 1,
        "events": EVENTS_IN_STREAM,
        "started": 1,
        "completed": 1,
        "cut": 0,
        "cancelled": 0,
    }


# --- in-process: exact delays and headers --------------------------------------------


async def test_delays_are_applied_in_order(
    mock_client: httpx2.AsyncClient, sleeper: RecordingSleep
) -> None:
    response = await mock_client.post(
        "/v1/chat/completions",
        json=STREAM,
        headers={"X-Mock-TTFT-Ms": "500", "X-Mock-Chunk-Delay-Ms": "20"},
    )

    assert response.headers["x-mock-fault"] == "slow_ttft,chunk_delay"
    assert sleeper.delays == [0.5] + [0.02] * (EVENTS_IN_STREAM - 1)


async def test_stream_faults_combine_with_latency(
    mock_client: httpx2.AsyncClient, sleeper: RecordingSleep
) -> None:
    response = await mock_client.post(
        "/v1/chat/completions",
        json=STREAM,
        headers={"X-Mock-Latency-Ms": "100", "X-Mock-TTFT-Ms": "200"},
    )

    assert response.headers["x-mock-fault"] == "latency,slow_ttft"
    assert sleeper.delays == [0.1, 0.2]  # latency before the headers, TTFT after


async def test_stream_faults_do_not_affect_plain_requests(
    mock_client: httpx2.AsyncClient, sleeper: RecordingSleep
) -> None:
    response = await mock_client.post(
        "/v1/chat/completions",
        json=BODY,
        headers={"X-Mock-TTFT-Ms": "500", "X-Mock-Cut-After-Chunks": "1"},
    )

    assert response.status_code == 200
    assert "x-mock-fault" not in response.headers
    assert sleeper.delays == []


async def test_stream_faults_from_defaults(mock_client: httpx2.AsyncClient) -> None:
    await mock_client.put("/_mock/faults", json={"cut_after_chunks": 2})

    with pytest.raises(InjectedStreamCut):
        await mock_client.post("/v1/chat/completions", json=STREAM)


async def test_stats_reset(mock_client: httpx2.AsyncClient) -> None:
    await mock_client.post("/v1/chat/completions", json=STREAM)

    assert (await mock_client.get("/_mock/stats")).json()["completed"] == 1
    assert (await mock_client.delete("/_mock/stats")).json() == {
        "requests": 0,
        "events": 0,
        "started": 0,
        "completed": 0,
        "cut": 0,
        "cancelled": 0,
    }


# --- the generator on its own ---------------------------------------------------------


async def collect(stream: AsyncIterator[bytes]) -> list[bytes]:
    return [event async for event in stream]


async def test_cut_after_zero_sends_nothing() -> None:
    stats_ = StreamStats()

    with pytest.raises(InjectedStreamCut):
        await collect(sse_stream([b"a", b"b"], pacing=StreamPacing(cut_after=0), stats=stats_))

    assert stats_ == StreamStats(started=1, cut=1)


async def test_cut_beyond_the_end_never_fires() -> None:
    stats_ = StreamStats()

    events = await collect(sse_stream([b"a", b"b"], pacing=StreamPacing(cut_after=5), stats=stats_))

    assert events == [b"a", b"b"]
    assert stats_ == StreamStats(events=2, started=1, completed=1)


async def test_cancellation_is_counted_and_not_swallowed() -> None:
    stats_ = StreamStats()

    async def consume() -> None:
        async for _ in sse_stream(
            [b"a", b"b"], pacing=StreamPacing(chunk_delay_s=10), stats=stats_
        ):
            pass

    task = asyncio.create_task(consume())
    await asyncio.sleep(0.01)  # the generator is now waiting before its second event
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task  # still cancelled: the generator did not swallow it
    assert stats_ == StreamStats(events=1, started=1, cancelled=1)


async def test_closing_the_generator_early_counts_as_cancelled() -> None:
    stats_ = StreamStats()
    stream = sse_stream([b"a", b"b"], stats=stats_)

    assert await anext(stream) == b"a"
    await stream.aclose()  # GeneratorExit at the yield, as when a consumer stops reading

    assert stats_ == StreamStats(started=1, cancelled=1)


async def test_sse_stream_works_without_stats() -> None:
    assert await collect(sse_stream([b"a"])) == [b"a"]


def test_stream_pacing_from_config() -> None:
    pacing = stream_pacing(FaultConfig(ttft_ms=1500, chunk_delay_ms=20, cut_after_chunks=4))

    assert pacing == StreamPacing(ttft_s=1.5, chunk_delay_s=0.02, cut_after=4)
    assert StreamPacing().kinds() == ()


def test_header_values_are_validated() -> None:
    with pytest.raises(ValueError, match="cut_after_chunks"):
        FaultConfig.model_validate({"cut_after_chunks": -1})
