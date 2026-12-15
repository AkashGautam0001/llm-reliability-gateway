"""The rate limiter never over-admits, under any arrival pattern (Hypothesis, real Redis).

The guarantee of a token bucket that starts full: over any run of ``elapsed`` seconds,
the cost it admits is at most ``capacity + rate * elapsed``. Hypothesis generates the
arrival pattern: waves of concurrent requests with random costs, random pauses between
them, spread over one to three Redis clients standing in for separate gateway instances,
on buckets of random size and refill rate. After every wave:

* admitted cost ≤ capacity + rate * elapsed, with ``elapsed`` read from Redis's own clock
  (``TIME``), the clock the script refills by;
* every decision is consistent: an allowed request has no ``Retry-After``, a refused one
  has a positive one, and ``remaining`` stays within ``0..capacity``;
* and the limiter isn't trivially safe: the first wave, on a full bucket, admits something.

Then the test is tested: a plausible non-atomic limiter (read in one call, write in the
next) must break the invariant, or the invariant would prove nothing.
"""

import asyncio
import os
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from redis.asyncio import Redis

from gateway.limits import Bucket, Decision, RateLimiter
from gateway.redis import create_redis_client
from gateway.settings import RedisSettings

# Floating-point slack only: tokens are floats in the script, and so is the bound.
EPSILON = 1e-6


class Limiter(Protocol):
    async def acquire(self, bucket: Bucket, cost: int = 1) -> Decision: ...


@dataclass(frozen=True)
class Wave:
    pause_s: float  # before the wave
    costs: tuple[int, ...]  # one request per cost, all sent at once


@dataclass(frozen=True)
class Pattern:
    capacity: int
    refill_per_s: float
    instances: int
    waves: tuple[Wave, ...]


@st.composite
def patterns(draw: st.DrawFn) -> Pattern:
    capacity = draw(st.integers(min_value=1, max_value=20))
    cost = st.integers(min_value=1, max_value=capacity)
    wave = st.builds(
        Wave,
        # Long enough for fast buckets to refill partly or fully, short enough to stay quick.
        pause_s=st.sampled_from([0.0, 0.001, 0.005, 0.01, 0.03]),
        costs=st.lists(cost, min_size=1, max_size=25).map(tuple),
    )
    return Pattern(
        capacity=capacity,
        # From "barely refills during the run" to "refills between waves".
        refill_per_s=draw(st.sampled_from([0.5, 10.0, 100.0, 1000.0])),
        instances=draw(st.integers(min_value=1, max_value=3)),
        waves=tuple(draw(st.lists(wave, min_size=1, max_size=6))),
    )


@pytest.fixture(scope="module")
def patient(redis_settings: RedisSettings) -> RedisSettings:
    """The test Redis with generous timeouts. These tests are about atomicity, not latency:
    a busy CI machine answering slowly must not fail them with a socket timeout."""
    return redis_settings.model_copy(update={"socket_timeout_s": 10.0, "pool_timeout_s": 10.0})


async def server_time_s(client: Redis) -> float:
    seconds, microseconds = await client.time()
    return seconds + microseconds / 1_000_000


async def check_pattern(
    pattern: Pattern, redis_settings: RedisSettings, make_limiter: Callable[[Redis], Limiter]
) -> None:
    """Run ``pattern`` against a fresh bucket; assert the invariants after every wave."""
    clients = [create_redis_client(redis_settings) for _ in range(pattern.instances)]
    bucket = Bucket(
        key=f"rl:invariant:{uuid.uuid4()}",
        capacity=pattern.capacity,
        refill_per_s=pattern.refill_per_s,
    )
    try:
        limiters = [make_limiter(client) for client in clients]
        # Taken before the first request, so the bucket (created full by that request)
        # can't have been refilling for longer than `elapsed` says.
        start = await server_time_s(clients[0])
        admitted = 0
        for number, wave in enumerate(pattern.waves):
            await asyncio.sleep(wave.pause_s)
            decisions: Sequence[Decision] = await asyncio.gather(
                *(
                    limiters[i % len(limiters)].acquire(bucket, cost)
                    for i, cost in enumerate(wave.costs)
                )
            )
            # Read after the wave, so `elapsed` covers every refill the script could see.
            elapsed = await server_time_s(clients[0]) - start
            admitted += sum(c for c, d in zip(wave.costs, decisions, strict=True) if d.allowed)

            bound = pattern.capacity + pattern.refill_per_s * elapsed
            assert admitted <= bound + EPSILON, (
                f"over-admitted after wave {number}: {admitted} > {bound:.3f} "
                f"(capacity {pattern.capacity}, rate {pattern.refill_per_s}/s, "
                f"elapsed {elapsed:.4f} s)"
            )
            for decision in decisions:
                assert 0 <= decision.remaining <= pattern.capacity
                if decision.allowed:
                    assert decision.retry_after_s == 0
                else:
                    assert decision.retry_after_s > 0
            if number == 0:
                assert any(d.allowed for d in decisions), "a full bucket refused everything"
    finally:
        await clients[0].delete(bucket.key)
        for client in clients:
            await client.aclose()


# Each example is one random pattern of up to 6 waves of up to 25 concurrent requests.
# CI (GitHub Actions sets CI=true) runs more of them; a local run stays quick.
EXAMPLES = 150 if os.environ.get("CI") else 40


@settings(max_examples=EXAMPLES, deadline=None)
@given(pattern=patterns())
def test_never_over_admits(patient: RedisSettings, pattern: Pattern) -> None:
    # A sync test running its own loop per example: every example gets fresh clients on
    # a fresh event loop, as each gateway process would.
    asyncio.run(check_pattern(pattern, patient, RateLimiter))


async def test_a_large_burst_across_instances_admits_exactly_capacity(
    patient: RedisSettings,
) -> None:
    """Four instances, 200 requests at once, 25 tokens and no refill to speak of."""
    clients = [create_redis_client(patient) for _ in range(4)]
    bucket = Bucket(key=f"rl:invariant:{uuid.uuid4()}", capacity=25, refill_per_s=0.001)
    try:
        decisions = await asyncio.gather(
            *(RateLimiter(clients[i % 4]).acquire(bucket) for i in range(200))
        )
    finally:
        await clients[0].delete(bucket.key)
        for client in clients:
            await client.aclose()

    assert sum(d.allowed for d in decisions) == 25


# --- the invariant can fail --------------------------------------------------------------------


class ReadThenWriteLimiter:
    """The bug the Lua script exists to prevent: the same token bucket, done as a read,
    a decision in Python, and a write. Correct one call at a time; under concurrency,
    every caller that reads before the first write sees the same tokens."""

    def __init__(self, client: Redis) -> None:
        self._client = client

    async def acquire(self, bucket: Bucket, cost: int = 1) -> Decision:
        now = time.time()
        tokens_raw, ts_raw = await self._client.hmget(bucket.key, ["tokens", "ts"])
        tokens = float(bucket.capacity) if tokens_raw is None else float(tokens_raw)
        ts = now if ts_raw is None else float(ts_raw)
        tokens = min(bucket.capacity, tokens + max(0.0, now - ts) * bucket.refill_per_s)
        allowed = tokens >= cost
        if allowed:
            tokens -= cost
        await self._client.hset(bucket.key, mapping={"tokens": tokens, "ts": now})
        missing = 0.0 if allowed else (cost - tokens) / bucket.refill_per_s
        return Decision(
            allowed=allowed,
            limit=bucket.capacity,
            remaining=int(tokens),
            retry_after_s=missing,
            reset_after_s=(bucket.capacity - tokens) / bucket.refill_per_s,
        )


def test_the_invariant_catches_a_non_atomic_limiter(patient: RedisSettings) -> None:
    burst = Pattern(capacity=5, refill_per_s=0.5, instances=2, waves=(Wave(0.0, (1,) * 50),))

    with pytest.raises(AssertionError, match="over-admitted"):
        asyncio.run(check_pattern(burst, patient, ReadThenWriteLimiter))


def test_the_same_burst_is_safe_with_the_real_limiter(patient: RedisSettings) -> None:
    burst = Pattern(capacity=5, refill_per_s=0.5, instances=2, waves=(Wave(0.0, (1,) * 50),))

    asyncio.run(check_pattern(burst, patient, RateLimiter))
