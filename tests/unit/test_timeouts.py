"""The attempt timeouts (first token, idle gap, total), each clamped to the deadline.

Real asyncio timers with short limits: what's being tested *is* asyncio.timeout. Limits
are tens of milliseconds and the fakes stall for seconds, so the outcome never depends
on scheduling luck; FakeClock is used only to put the deadline in a known state.
"""

import asyncio
import inspect
from collections.abc import AsyncIterator

import pytest

from gateway.core.deadline import Deadline
from gateway.domain import ChatChunk, ChatRequest, ChatResult, ErrorCategory, ProviderError
from gateway.domain.chat import Message, Role, TextPart
from gateway.providers import CallTimeouts
from gateway.resilience.timeouts import call_timeouts, complete_within, stream_within
from gateway.routing.config import Timeouts
from tests.fakes import FakeClock, FakeProvider

REQUEST = ChatRequest(model="fast", messages=(Message(role=Role.USER, content=(TextPart("hi"),)),))
FAST = Timeouts(connect_s=0.05, ttft_s=0.05, idle_s=0.05, total_s=0.1)
STALL_S = 5.0  # far longer than any limit here


def roomy_deadline() -> Deadline:
    return Deadline.after(60)


class Stalling(FakeProvider):
    """Yields ``chunks`` with ``gaps[i]`` seconds before chunk ``i``; records cancellation."""

    def __init__(self, gaps: list[float], *, complete_delay_s: float = 0) -> None:
        super().__init__(name="stall", delay_s=complete_delay_s)
        self.gaps = gaps
        self.cancelled = False
        self.generator: AsyncIterator[ChatChunk] | None = None

    def stream(
        self, request: ChatRequest, *, model: str, timeouts: CallTimeouts | None = None
    ) -> AsyncIterator[ChatChunk]:
        self.timeouts.append(timeouts)
        self.generator = self._stream()
        return self.generator

    async def _stream(self) -> AsyncIterator[ChatChunk]:
        try:
            for index, gap in enumerate(self.gaps):
                await asyncio.sleep(gap)
                yield ChatChunk(content=f"c{index}")
        except asyncio.CancelledError:
            self.cancelled = True
            raise


async def drain(chunks: AsyncIterator[ChatChunk]) -> tuple[list[str], ProviderError | None]:
    received: list[str] = []
    try:
        async for chunk in chunks:
            received.append(chunk.content or "")
    except ProviderError as exc:
        return received, exc
    return received, None


# --- socket-level limits ---------------------------------------------------------------------


def test_call_timeouts_for_a_json_call_read_for_the_whole_total() -> None:
    timeouts = Timeouts(connect_s=3, ttft_s=5, idle_s=10, total_s=30)
    assert call_timeouts(timeouts, roomy_deadline(), streaming=False) == CallTimeouts(3, 30)


def test_call_timeouts_for_a_stream_read_for_the_longest_single_wait() -> None:
    timeouts = Timeouts(connect_s=3, ttft_s=5, idle_s=10, total_s=30)
    assert call_timeouts(timeouts, roomy_deadline(), streaming=True) == CallTimeouts(3, 10)


def test_call_timeouts_are_clamped_to_the_deadline() -> None:
    timeouts = Timeouts(connect_s=3, ttft_s=5, idle_s=10, total_s=30)
    clock = FakeClock()
    deadline = Deadline.after(10, clock=clock)
    clock.advance(8)
    assert call_timeouts(timeouts, deadline, streaming=False) == CallTimeouts(2, 2)


# --- non-streamed: total ---------------------------------------------------------------------


async def test_complete_within_returns_a_timely_answer_and_passes_socket_limits() -> None:
    provider = FakeProvider()
    result = await complete_within(
        provider, REQUEST, model="m", timeouts=FAST, deadline=roomy_deadline()
    )
    assert isinstance(result, ChatResult)
    [passed] = provider.timeouts
    assert passed == CallTimeouts(connect_s=0.05, read_s=0.1)


async def test_complete_within_times_out_at_total() -> None:
    provider = FakeProvider(delay_s=STALL_S)
    loop = asyncio.get_running_loop()
    start = loop.time()
    with pytest.raises(ProviderError) as info:
        await complete_within(
            provider, REQUEST, model="m", timeouts=FAST, deadline=roomy_deadline()
        )
    assert loop.time() - start < 1
    assert info.value.category is ErrorCategory.TIMEOUT
    assert info.value.provider == "fake"
    assert "within 0.1s (its timeout)" in info.value.message


async def test_complete_within_stops_at_the_deadline_when_it_comes_first() -> None:
    provider = FakeProvider(delay_s=STALL_S)
    timeouts = Timeouts(total_s=30)
    with pytest.raises(ProviderError) as info:
        await complete_within(
            provider, REQUEST, model="m", timeouts=timeouts, deadline=Deadline.after(0.05)
        )
    assert info.value.category is ErrorCategory.TIMEOUT
    assert "(the request deadline)" in info.value.message


async def test_complete_within_does_not_call_with_no_time_left() -> None:
    clock = FakeClock()
    deadline = Deadline.after(1, clock=clock)
    clock.advance(1)
    provider = FakeProvider()
    with pytest.raises(ProviderError, match="request deadline"):
        await complete_within(provider, REQUEST, model="m", timeouts=FAST, deadline=deadline)
    assert provider.calls == []


async def test_complete_within_leaves_a_foreign_timeout_error_alone() -> None:
    class Raising(FakeProvider):
        async def complete(
            self, request: ChatRequest, *, model: str, timeouts: CallTimeouts | None = None
        ) -> ChatResult:
            raise TimeoutError("not from our timer")

    with pytest.raises(TimeoutError, match="not from our timer"):
        await complete_within(
            Raising(), REQUEST, model="m", timeouts=FAST, deadline=roomy_deadline()
        )


async def test_complete_within_passes_provider_errors_through() -> None:
    error = ProviderError(ErrorCategory.SERVER, "boom", provider="fake")
    with pytest.raises(ProviderError) as info:
        await complete_within(
            FakeProvider(error=error), REQUEST, model="m", timeouts=FAST, deadline=roomy_deadline()
        )
    assert info.value is error


# --- streamed: first token and idle gap ------------------------------------------------------


async def test_a_timely_stream_passes_through_whole() -> None:
    provider = Stalling([0, 0.01, 0.01])
    received, error = await drain(
        stream_within(provider, REQUEST, model="m", timeouts=FAST, deadline=roomy_deadline())
    )
    assert (received, error) == (["c0", "c1", "c2"], None)
    assert provider.timeouts == [CallTimeouts(connect_s=0.05, read_s=0.05)]


async def test_slow_first_token_times_out_and_cancels_the_upstream() -> None:
    provider = Stalling([STALL_S])
    received, error = await drain(
        stream_within(provider, REQUEST, model="m", timeouts=FAST, deadline=roomy_deadline())
    )
    assert received == []
    assert error is not None
    assert error.category is ErrorCategory.TIMEOUT
    assert "the first token did not arrive within 0.05s (its timeout)" in error.message
    assert provider.cancelled
    assert provider.generator is not None
    assert inspect.getasyncgenstate(provider.generator) == inspect.AGEN_CLOSED  # type: ignore[arg-type]


async def test_a_stall_mid_stream_is_an_idle_timeout() -> None:
    provider = Stalling([0, 0.01, STALL_S])
    received, error = await drain(
        stream_within(provider, REQUEST, model="m", timeouts=FAST, deadline=roomy_deadline())
    )
    assert received == ["c0", "c1"]
    assert error is not None
    assert "the next chunk did not arrive within 0.05s (its timeout)" in error.message
    assert provider.cancelled


async def test_first_token_may_be_slower_than_the_idle_gap() -> None:
    timeouts = Timeouts(connect_s=0.05, ttft_s=0.5, idle_s=0.05, total_s=1)
    provider = Stalling([0.15, 0.01])
    received, error = await drain(
        stream_within(provider, REQUEST, model="m", timeouts=timeouts, deadline=roomy_deadline())
    )
    assert (received, error) == (["c0", "c1"], None)


async def test_a_flowing_stream_may_outlast_total() -> None:
    """total_s bounds the wait for the first chunk; a stream that keeps talking is fine."""
    timeouts = Timeouts(connect_s=0.05, ttft_s=0.1, idle_s=0.1, total_s=0.1)
    provider = Stalling([0.03] * 8)  # ~0.24 s in all, every gap well under idle
    received, error = await drain(
        stream_within(provider, REQUEST, model="m", timeouts=timeouts, deadline=roomy_deadline())
    )
    assert error is None
    assert len(received) == 8


async def test_a_slow_consumer_is_not_an_idle_provider() -> None:
    provider = Stalling([0, 0, 0])
    received = []
    async for chunk in stream_within(
        provider, REQUEST, model="m", timeouts=FAST, deadline=roomy_deadline()
    ):
        received.append(chunk.content)
        await asyncio.sleep(0.15)  # three times the idle limit, on *our* side
    assert received == ["c0", "c1", "c2"]


async def test_the_deadline_cuts_a_stream_that_would_otherwise_go_on() -> None:
    timeouts = Timeouts(connect_s=1, ttft_s=1, idle_s=1, total_s=1)
    provider = Stalling([0, 0.02, STALL_S])
    received, error = await drain(
        stream_within(provider, REQUEST, model="m", timeouts=timeouts, deadline=Deadline.after(0.1))
    )
    assert received == ["c0", "c1"]
    assert error is not None
    assert "(the request deadline)" in error.message


async def test_an_expired_deadline_stops_before_waiting_for_the_next_chunk() -> None:
    clock = FakeClock()
    deadline = Deadline.after(10, clock=clock)
    provider = Stalling([0, 0])
    chunks = stream_within(provider, REQUEST, model="m", timeouts=Timeouts(), deadline=deadline)
    assert (await anext(chunks)).content == "c0"
    clock.advance(10)  # the deadline passes while the client reads c0
    with pytest.raises(ProviderError, match="next chunk did not arrive within 0s"):
        await anext(chunks)
    assert provider.generator is not None
    assert inspect.getasyncgenstate(provider.generator) == inspect.AGEN_CLOSED  # type: ignore[arg-type]


async def test_closing_early_closes_the_upstream() -> None:
    provider = Stalling([0, 0, 0])
    chunks = stream_within(provider, REQUEST, model="m", timeouts=FAST, deadline=roomy_deadline())
    await anext(chunks)
    await chunks.aclose()  # type: ignore[attr-defined]
    assert provider.generator is not None
    assert inspect.getasyncgenstate(provider.generator) == inspect.AGEN_CLOSED  # type: ignore[arg-type]


async def test_provider_errors_mid_stream_pass_through() -> None:
    provider = FakeProvider()
    error = ProviderError(ErrorCategory.SERVER, "cut", provider="fake")
    provider.chunks = (ChatChunk(content="a"), error)
    received, raised = await drain(
        stream_within(provider, REQUEST, model="m", timeouts=FAST, deadline=roomy_deadline())
    )
    assert (received, raised) == (["a"], error)
    assert provider.closed == 1


async def test_a_foreign_timeout_error_mid_stream_is_left_alone() -> None:
    class Raising(FakeProvider):
        async def stream(
            self, request: ChatRequest, *, model: str, timeouts: CallTimeouts | None = None
        ) -> AsyncIterator[ChatChunk]:
            yield ChatChunk(content="a")
            raise TimeoutError("not from our timer")

    chunks = stream_within(Raising(), REQUEST, model="m", timeouts=FAST, deadline=roomy_deadline())
    await anext(chunks)
    with pytest.raises(TimeoutError, match="not from our timer"):
        await anext(chunks)


async def test_a_plain_iterator_is_not_closed() -> None:
    """Only generators have aclose(); any other iterator is simply dropped."""

    class Chunks:
        def __init__(self) -> None:
            self.left = [ChatChunk(content="x")]

        def __aiter__(self) -> "Chunks":
            return self

        async def __anext__(self) -> ChatChunk:
            if not self.left:
                raise StopAsyncIteration
            return self.left.pop()

    class Plain(FakeProvider):
        def stream(
            self, request: ChatRequest, *, model: str, timeouts: CallTimeouts | None = None
        ) -> AsyncIterator[ChatChunk]:
            return Chunks()

    received, error = await drain(
        stream_within(Plain(), REQUEST, model="m", timeouts=FAST, deadline=roomy_deadline())
    )
    assert (received, error) == (["x"], None)
