"""Providers failing in every way we know, and clients that misbehave: what the caller sees,
how fast, and what it costs."""

import asyncio
import json
import time
from typing import Any

import httpx2
import pytest

from tests.chaos.stack import (
    CHAT,
    COOLDOWN_S,
    SLACK_S,
    STREAM,
    TOTAL_S,
    TTFT_S,
    URL,
    Caller,
    Mock,
    Outcome,
    Stack,
    candidates,
    eventually,
    latency_ms,
    success_rate,
)

pytestmark = pytest.mark.chaos
Evidence = dict[str, Any]
CIRCUIT = {"provider": "mock", "model": "mock-small"}
OPEN = 2.0


@pytest.mark.scenario(1, "Primary returns 500 on all calls", "Retry, fall back, breaker opens")
async def test_primary_down(
    stack: Stack, ordinary: Caller, primary: Mock, evidence: Evidence
) -> None:
    stack.configure(breaker={"cooldown_s": 60})  # so nothing probes it while we count
    primary.faults(error_rate=1.0, error_status=500)

    outcomes = [await ordinary() for _ in range(50)]
    reached_primary = primary.stats()["requests"]
    without_fallback = [await ordinary({**CHAT, "model": "solo"}) for _ in range(20)]

    evidence["requests"] = len(outcomes)
    evidence["success_rate"] = success_rate(outcomes)
    evidence["success_rate_without_fallback"] = success_rate(without_fallback)
    evidence["attempts_of_first_request"] = outcomes[0].attempts
    evidence["calls_that_reached_the_primary"] = reached_primary
    evidence["latency_ms"] = latency_ms(outcomes)
    evidence["circuit_state"] = await ordinary.metric("gateway_circuit_state", **CIRCUIT)
    assert evidence["success_rate"] == 1.0
    assert {outcome.served_by for outcome in outcomes} == {"openai"}
    assert outcomes[0].attempts == 3  # the primary, its retry, the backup
    assert outcomes[-1].attempts == 1  # straight to the backup
    assert reached_primary == 5  # the breaker's min_calls, and not one more
    assert evidence["circuit_state"] == OPEN
    assert evidence["success_rate_without_fallback"] == 0.0


@pytest.mark.scenario(
    2, "Primary returns 429 with Retry-After", "Honoured if short, else fall back at once"
)
async def test_rate_limited_primary(
    stack: Stack, ordinary: Caller, primary: Mock, evidence: Evidence
) -> None:
    primary.scenario("rate_limited")  # Retry-After: 2, more than we wait for
    long = await ordinary()

    primary.faults(error_rate=1.0, error_status=429, retry_after_s=1, recover_after_s=0.5)
    short = await ordinary()

    evidence["retry_after_2s"] = {"served_by": long.served_by, "elapsed_s": long.elapsed_s}
    evidence["retry_after_1s"] = {"served_by": short.served_by, "elapsed_s": short.elapsed_s}
    assert (long.served_by, long.attempts) == ("openai", 2)
    assert long.elapsed_s < SLACK_S
    assert (short.served_by, short.attempts) == ("mock", 2)
    assert short.elapsed_s >= 0.95
    # Backpressure isn't an outage: the breaker stays closed.
    assert await ordinary.metric("gateway_circuit_state", **CIRCUIT) == 0


@pytest.mark.scenario(3, "Primary hangs", "Timeout, then fallback, within the deadline")
async def test_hanging_primary(
    stack: Stack, ordinary: Caller, primary: Mock, evidence: Evidence
) -> None:
    primary.scenario("hanging")
    deadline_s = 8

    first = await asyncio.gather(*(ordinary(x_request_deadline=str(deadline_s)) for _ in range(5)))
    after = [await ordinary() for _ in range(20)]  # the breaker is open by now

    evidence["deadline_s"] = deadline_s
    evidence["while_timing_out_ms"] = latency_ms(first)
    evidence["once_the_breaker_is_open_ms"] = latency_ms(after)
    assert {outcome.served_by for outcome in (*first, *after)} == {"openai"}
    for outcome in first:
        assert outcome.elapsed_s < 2 * TOTAL_S + SLACK_S < deadline_s
    assert all(outcome.attempts == 1 for outcome in after)
    assert max(outcome.elapsed_s for outcome in after) < TOTAL_S / 2


@pytest.mark.scenario(4, "TTFT exceeded on streams", "Fallback before any token is sent")
async def test_slow_first_token(
    stack: Stack, ordinary: Caller, primary: Mock, evidence: Evidence
) -> None:
    primary.scenario("slow_first_token")  # 5 s

    outcome = await ordinary(STREAM)

    evidence["served_by"] = outcome.served_by
    evidence["attempts"] = outcome.attempts
    evidence["elapsed_s"] = outcome.elapsed_s
    assert (outcome.status, outcome.served_by) == (200, "openai")
    assert outcome.elapsed_s < 2 * TTFT_S + SLACK_S
    events = outcome.events()
    assert events[-1] == "[DONE]"
    # One answer, whole: the role comes once, then all of the text.
    deltas = [json.loads(event)["choices"][0]["delta"] for event in events[:-1]]
    assert sum(bool(delta.get("role")) for delta in deltas) == 1
    text = "".join(delta.get("content") or "" for delta in deltas)
    assert text == "Mock reply to: Tell me"


@pytest.mark.scenario(5, "Stream cut mid-response", "Structured error event, no splice")
async def test_stream_cut(
    stack: Stack, ordinary: Caller, primary: Mock, backup: Mock, evidence: Evidence
) -> None:
    primary.scenario("stream_cut")

    outcome = await ordinary(STREAM)

    events = outcome.events()
    evidence["events_before_the_error"] = len(events) - 1
    evidence["last_event"] = json.loads(events[-1])
    evidence["calls_to_the_backup"] = backup.stats()["requests"]
    assert (outcome.status, outcome.served_by) == (200, "mock")
    assert evidence["last_event"]["error"]["code"] == "upstream_error"
    assert "[DONE]" not in events
    assert evidence["calls_to_the_backup"] == 0


@pytest.mark.scenario(6, "Malformed JSON from provider", "Fall back, or 502 with nowhere to go")
async def test_garbage_from_the_primary(
    stack: Stack, ordinary: Caller, primary: Mock, evidence: Evidence
) -> None:
    primary.scenario("garbage_responses")

    with_fallback = await ordinary()
    alone = await ordinary({**CHAT, "model": "solo"})

    evidence["with_fallback"] = {"status": with_fallback.status, "by": with_fallback.served_by}
    evidence["without_fallback"] = {"status": alone.status, "code": alone.error_code}
    assert (with_fallback.served_by, with_fallback.attempts) == ("openai", 2)
    assert (alone.status, alone.error_code) == (502, "upstream_error")


@pytest.mark.scenario(7, "All providers down", "Fast 503, no hang")
async def test_everything_down(
    stack: Stack, ordinary: Caller, primary: Mock, backup: Mock, evidence: Evidence
) -> None:
    stack.configure(breaker={"cooldown_s": 60})
    for mock in (primary, backup):
        mock.scenario("primary_down")
    opening: list[Outcome] = []
    while not opening or opening[-1].error_code != "all_providers_unavailable":
        opening.append(await ordinary())
        assert len(opening) < 20, "the breakers never opened"
    calls_before = primary.stats()["requests"] + backup.stats()["requests"]

    outcomes = [await ordinary() for _ in range(50)]

    calls = primary.stats()["requests"] + backup.stats()["requests"] - calls_before
    evidence["requests_until_both_breakers_opened"] = len(opening) - 1
    evidence["latency_ms_after"] = latency_ms(outcomes)
    evidence["provider_calls_after"] = calls
    assert {(o.status, o.error_code) for o in outcomes} == {(503, "all_providers_unavailable")}
    assert all(int(outcome.headers["retry-after"]) > 0 for outcome in outcomes)
    assert calls == 0
    assert evidence["latency_ms_after"]["p95"] < 250


@pytest.mark.scenario(10, "Client disconnects mid-stream", "Upstream cancelled, cost stops")
async def test_client_leaves(
    stack: Stack, ordinary: Caller, http: httpx2.AsyncClient, primary: Mock, evidence: Evidence
) -> None:
    primary.faults(chunk_delay_ms=200)
    words = 100  # 20 s of stream, if it were read to the end
    body = {**STREAM, "messages": [{"role": "user", "content": "word " * words}]}
    request_id = f"chaos-leaves-{time.time_ns()}"
    headers = {**ordinary.headers, "X-Request-Id": request_id}

    async with http.stream("POST", f"{ordinary.url}{URL}", json=body, headers=headers) as response:
        lines = response.aiter_lines()
        for _ in range(10):  # 5 events, each followed by an empty line
            await anext(lines)

    async def cancelled() -> bool:
        return (await asyncio.to_thread(primary.stats))["cancelled"] == 1

    noticed_s = await eventually(cancelled, within_s=5)
    query = (
        "SELECT output_tokens, cost_usd, usage_estimated FROM usage_events "  # noqa: S608
        f"WHERE request_id = '{request_id}'"  # our own value
    )

    async def recorded() -> bool:
        return bool(await asyncio.to_thread(stack.sql, query))

    await eventually(recorded, within_s=15)
    output_tokens, cost, estimated = stack.sql(query).split("|")

    evidence["upstream_cancelled_after_s"] = noticed_s
    evidence["events_the_provider_sent"] = primary.stats()["events"]
    evidence["output_tokens_charged"] = int(output_tokens)
    evidence["output_tokens_of_the_whole_answer"] = words + 3
    evidence["cost_usd"] = cost
    assert primary.stats()["completed"] == 0
    assert 0 < int(output_tokens) < 30
    assert float(cost) > 0
    assert estimated == "t"


@pytest.mark.slow
@pytest.mark.scenario(
    14, "Provider degraded for a minute (retry storm)", "The retry budget bounds upstream load"
)
async def test_retry_storm(
    stack: Stack, ordinary: Caller, primary: Mock, evidence: Evidence
) -> None:
    """Breakers are made to never open, to see what the retry budget does on its own."""
    never_opens = {"failure_rate": 1.0}
    rate, ratio, floor, window_s = 20, 0.1, 10, 10

    async def storm(duration_s: float) -> Evidence:
        primary.reset()
        primary.scenario("primary_down")
        outcomes = await ordinary.at_rate(rate, duration_s)
        calls = primary.stats()["requests"]
        return {
            "duration_s": duration_s,
            "requests": len(outcomes),
            "calls_to_the_failing_provider": calls,
            "load_multiplier": round(calls / len(outcomes), 3),
            "success_rate": success_rate(outcomes),
            "latency_ms": latency_ms(outcomes),
        }

    stack.configure(breaker=never_opens, retry={"budget_ratio": 1.0, "budget_floor": 100_000})
    unlimited = await storm(15)
    stack.configure(breaker=never_opens)
    duration_s = 60
    limited = await storm(duration_s)

    evidence["without_a_budget"] = unlimited
    evidence["with_the_budget"] = limited
    # The floor is per window, and counts leave a window up to a tenth of it early: so
    # many floors fit in the run, plus the one it starts with.
    floors = duration_s / (window_s * 0.9) + 1
    most = limited["requests"] * (1 + ratio) + floor * floors
    evidence["bound_on_calls"] = round(most)
    assert unlimited["load_multiplier"] == 2.0  # every request retried
    assert limited["calls_to_the_failing_provider"] <= most
    assert limited["success_rate"] == unlimited["success_rate"] == 1.0


# Reads many streams at a trickle. Run inside the network: from the host, Docker's port
# proxy would read ahead for the client.
SLOW_CLIENTS = r"""
import json, socket, sys, threading, time

key, clients, words, seconds = sys.argv[1], *map(int, sys.argv[2:])
body = json.dumps({
    "model": "chat",
    "stream": True,
    "messages": [{"role": "user", "content": "a " * words}],
}).encode()
head = (
    "POST /v1/chat/completions HTTP/1.1\r\nHost: gateway\r\n"
    f"Authorization: Bearer {key}\r\n"
    f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n"
).encode()
received = [0] * clients

def client(index):
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
        sock.connect(("gateway", 8000))
        sock.sendall(head + body)
        until = time.monotonic() + seconds
        while time.monotonic() < until:
            data = sock.recv(256)
            if not data:
                break
            received[index] += len(data)
            time.sleep(0.25)

threads = [threading.Thread(target=client, args=(index,)) for index in range(clients)]
for thread in threads:
    thread.start()
for thread in threads:
    thread.join()
print(json.dumps(received))
"""


@pytest.mark.slow
@pytest.mark.scenario(17, "Slow client streaming", "Memory bounded; backpressure works")
async def test_slow_clients(
    stack: Stack, ordinary: Caller, primary: Mock, evidence: Evidence
) -> None:
    clients, words, seconds = 20, 100_000, 40
    # The mock builds all these long answers at once, in one process: give it time, or some
    # streams fall back to the other provider, where we aren't counting.
    patient = candidates("mock", ttft_s=20, idle_s=20, total_s=55)
    stack.configure(aliases={"chat": patient})
    run = ("exec", "-T", "mock-b", "python", "-c", SLOW_CLIENTS, ordinary.key)
    before_mb = await asyncio.to_thread(stack.gateway_rss_mb)
    reading = asyncio.create_task(
        asyncio.to_thread(stack.compose, *run, str(clients), str(words), str(seconds))
    )
    samples: list[Evidence] = []
    started = time.monotonic()
    while not reading.done():
        rss_mb, stats = await asyncio.gather(
            asyncio.to_thread(stack.gateway_rss_mb), asyncio.to_thread(primary.stats)
        )
        other = await ordinary({**CHAT, "model": "other"})
        samples.append(
            {
                "t_s": round(time.monotonic() - started, 1),
                "gateway_rss_mb": round(rss_mb, 1),
                "events_sent_by_the_provider": stats["events"],
                "open_streams": stats["started"] - stats["completed"] - stats["cancelled"],
                "another_request": {"status": other.status, "ms": other.elapsed_s * 1000},
            }
        )
        await asyncio.sleep(1)
    received = json.loads(await reading)

    evidence["clients"] = clients
    evidence["bytes_read_by_each_client"] = {"min": min(received), "max": max(received)}
    evidence["events_if_nothing_held_back"] = clients * words
    evidence["gateway_rss_mb_before"] = round(before_mb, 1)
    evidence["timeline"] = samples
    steady = [sample for sample in samples if seconds / 2 <= sample["t_s"] <= seconds - 3]
    assert all(sample["open_streams"] == clients for sample in steady)
    assert all(sample["another_request"]["status"] == 200 for sample in samples)
    # Once the socket buffers are full, the provider is held back to the clients' trickle,
    # with most of the answers unsent, and nothing piles up in our memory.
    sent = [sample["events_sent_by_the_provider"] for sample in steady]
    assert sent[-1] < clients * words * 0.75
    assert sent[-1] - sent[0] < clients * words * 0.02
    assert max(sample["gateway_rss_mb"] for sample in steady) - before_mb < 60
    assert steady[-1]["gateway_rss_mb"] - steady[0]["gateway_rss_mb"] < 10


@pytest.mark.scenario(18, "Provider recovers", "Probes close the breaker; traffic returns")
async def test_recovery(stack: Stack, ordinary: Caller, primary: Mock, evidence: Evidence) -> None:
    outage_s = 5.0
    assert (await ordinary()).served_by == "mock"
    primary.faults(error_rate=1.0, error_status=503, recover_after_s=outage_s)
    started = time.monotonic()
    timeline: list[Evidence] = []
    outcomes = []
    while True:
        outcome = await ordinary()
        outcomes.append(outcome)
        state = await ordinary.metric("gateway_circuit_state", **CIRCUIT)
        now = {"served_by": outcome.served_by, "circuit": state}
        if not timeline or {key: timeline[-1][key] for key in now} != now:
            timeline.append({"t_s": round(time.monotonic() - started, 2), **now})
        if outcome.served_by == "mock" and state == 0:
            break
        assert time.monotonic() - started < 30, timeline
        await asyncio.sleep(0.1)

    opened = next(entry["t_s"] for entry in timeline if entry["circuit"] == OPEN)
    evidence["outage_s"] = outage_s
    evidence["requests"] = len(outcomes)
    evidence["success_rate"] = success_rate(outcomes)
    evidence["breaker_opened_after_s"] = opened
    evidence["traffic_back_s_after_recovery"] = round(timeline[-1]["t_s"] - outage_s, 2)
    evidence["timeline"] = timeline
    assert evidence["success_rate"] == 1.0
    assert opened < 2
    # At worst, recovery comes just after a probe failed: one more cooldown.
    assert 0 <= evidence["traffic_back_s_after_recovery"] < COOLDOWN_S + SLACK_S
