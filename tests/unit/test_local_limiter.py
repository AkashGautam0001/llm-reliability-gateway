"""Rate limiting with Redis down: the in-memory buckets and the switch between the two."""

import asyncio
import logging

import pytest
from redis.exceptions import ConnectionError as RedisConnectionError

from gateway.limits import Bucket, Decision, DegradingRateLimiter, Limiter, LocalRateLimiter
from gateway.resilience.breaker import BreakerState
from tests.fakes import FakeClock

BUCKET = Bucket(key="rl:k:req", capacity=4, refill_per_s=2.0)


# --- the local token bucket ---------------------------------------------------------------------


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


async def test_a_burst_up_to_capacity_then_throttled(clock: FakeClock) -> None:
    limiter = LocalRateLimiter(clock=clock)

    decisions = [await limiter.acquire(BUCKET) for _ in range(5)]

    assert [d.allowed for d in decisions] == [True] * 4 + [False]
    assert [d.remaining for d in decisions] == [3, 2, 1, 0, 0]
    assert decisions[-1].retry_after_s == pytest.approx(0.5)  # a token every 0.5 s
    assert decisions[-1].reset_after_s == pytest.approx(2.0)


async def test_tokens_come_back_at_the_refill_rate_up_to_capacity(clock: FakeClock) -> None:
    limiter = LocalRateLimiter(clock=clock)
    for _ in range(4):
        await limiter.acquire(BUCKET)

    clock.advance(1.0)  # two tokens back
    assert [(await limiter.acquire(BUCKET)).allowed for _ in range(3)] == [True, True, False]
    clock.advance(3600)
    assert (await limiter.acquire(BUCKET)).remaining == 3  # full again, not more


async def test_adjust_refunds_up_to_capacity_and_charges_into_debt(clock: FakeClock) -> None:
    limiter = LocalRateLimiter(clock=clock)
    await limiter.acquire(BUCKET, 3)

    assert await limiter.adjust(BUCKET, 100) == 4
    assert await limiter.adjust(BUCKET, -10) == -6
    refused = await limiter.acquire(BUCKET)
    assert not refused.allowed
    assert refused.remaining == 0
    assert refused.retry_after_s == pytest.approx(3.5)  # 7 tokens at 2 a second


async def test_buckets_are_per_key(clock: FakeClock) -> None:
    limiter = LocalRateLimiter(clock=clock)
    other = Bucket(key="rl:other:req", capacity=4, refill_per_s=2.0)
    for _ in range(4):
        await limiter.acquire(BUCKET)

    assert (await limiter.acquire(other)).allowed


async def test_memory_stays_bounded(clock: FakeClock) -> None:
    limiter = LocalRateLimiter(clock=clock, max_buckets=10)

    for i in range(100):
        await limiter.acquire(Bucket(key=f"rl:{i}:req", capacity=4, refill_per_s=2.0))
        clock.advance(0.01)

    assert len(limiter) <= 10


async def test_full_buckets_are_dropped_first(clock: FakeClock) -> None:
    limiter = LocalRateLimiter(clock=clock, max_buckets=3)
    busy = Bucket(key="rl:busy:req", capacity=100, refill_per_s=0.001)
    await limiter.acquire(busy, 50)  # far from full: must survive the prune
    for i in range(5):
        await limiter.acquire(Bucket(key=f"rl:{i}:req", capacity=4, refill_per_s=2.0))
        clock.advance(10)  # each refills completely before the next arrives

    assert (await limiter.acquire(busy)).remaining == 49  # its debt wasn't forgotten


# --- Redis, or local when it's down -------------------------------------------------------------


class FlakyRemote(Limiter):
    """Stands in for Redis: answers, or raises ``RedisError`` while ``down``."""

    def __init__(self) -> None:
        self.down = False
        self.calls = 0
        self.hang = False

    async def acquire(self, bucket: Bucket, cost: int = 1) -> Decision:
        self.calls += 1
        if self.hang:
            await asyncio.sleep(3600)
        if self.down:
            raise RedisConnectionError("connection refused")
        return Decision(True, bucket.capacity, bucket.capacity - cost, 0, 1)

    async def adjust(self, bucket: Bucket, delta: int) -> int:
        self.calls += 1
        if self.down:
            raise RedisConnectionError("connection refused")
        return bucket.capacity


@pytest.fixture
def remote() -> FlakyRemote:
    return FlakyRemote()


@pytest.fixture
def degrading(remote: FlakyRemote, clock: FakeClock) -> DegradingRateLimiter:
    return DegradingRateLimiter(
        remote, LocalRateLimiter(clock=clock), share=0.25, cooldown_s=5.0, clock=clock
    )


RPM_8 = Bucket(key="rl:k:req", capacity=8, refill_per_s=8 / 60)


async def test_while_redis_answers_it_decides(
    degrading: DegradingRateLimiter, remote: FlakyRemote
) -> None:
    decision = await degrading.acquire(RPM_8)

    assert decision.limit == 8
    assert remote.calls == 1
    assert degrading.local_decisions == 0


async def test_with_redis_down_the_local_share_decides(
    degrading: DegradingRateLimiter, remote: FlakyRemote, caplog: pytest.LogCaptureFixture
) -> None:
    remote.down = True

    with caplog.at_level(logging.WARNING, logger="gateway.limits"):
        decisions = [await degrading.acquire(RPM_8) for _ in range(3)]

    assert [d.allowed for d in decisions] == [True, True, False]  # a quarter of 8
    assert decisions[0].limit == 2
    assert degrading.local_decisions == 3
    assert "redis_degraded" in caplog.text


async def test_the_breaker_stops_waiting_on_a_dead_redis(
    degrading: DegradingRateLimiter, remote: FlakyRemote
) -> None:
    remote.down = True

    for _ in range(10):
        await degrading.acquire(RPM_8)

    assert remote.calls == 2  # two failures opened it; the other 8 never tried
    assert degrading.breaker.state is BreakerState.OPEN


async def test_redis_is_tried_again_after_the_cooldown_and_takes_over(
    degrading: DegradingRateLimiter,
    remote: FlakyRemote,
    clock: FakeClock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    remote.down = True
    for _ in range(2):
        await degrading.acquire(RPM_8)
    remote.down = False

    clock.advance(4.9)
    await degrading.acquire(RPM_8)
    assert remote.calls == 2  # still cooling down
    clock.advance(0.1)
    with caplog.at_level(logging.INFO, logger="gateway.limits"):
        recovered = await degrading.acquire(RPM_8)  # the probe

    assert recovered.limit == 8
    assert degrading.breaker.state is BreakerState.CLOSED
    assert "redis_recovered" in caplog.text


async def test_a_reservation_is_settled_where_it_was_taken(
    degrading: DegradingRateLimiter, remote: FlakyRemote
) -> None:
    tokens = Bucket(key="rl:k:tok", capacity=1000, refill_per_s=0.001)
    remote.down = True
    _, reservation = await degrading.reserve(tokens, 300)
    assert reservation is not None
    assert reservation.reserved == 250  # the whole local share: 1000 x 0.25
    remote.down = False  # back before the call ended

    assert await reservation.settle(50) == 200  # refunded locally, not to Redis
    assert remote.calls == 1  # only the failed reserve


async def test_a_cancelled_call_frees_the_probe_slot(
    degrading: DegradingRateLimiter, remote: FlakyRemote, clock: FakeClock
) -> None:
    remote.down = True
    for _ in range(2):
        await degrading.acquire(RPM_8)
    clock.advance(5.0)
    remote.down, remote.hang = False, True

    probe = asyncio.create_task(degrading.acquire(RPM_8))
    await asyncio.sleep(0)
    probe.cancel()
    with pytest.raises(asyncio.CancelledError):
        await probe
    remote.hang = False

    assert (await degrading.acquire(RPM_8)).limit == 8  # another probe got through
    assert degrading.breaker.state is BreakerState.CLOSED


@pytest.mark.parametrize("share", [0.0, 1.5])
def test_a_share_outside_zero_to_one_is_refused(remote: FlakyRemote, share: float) -> None:
    with pytest.raises(ValueError, match="share"):
        DegradingRateLimiter(remote, LocalRateLimiter(), share=share, cooldown_s=1.0)
