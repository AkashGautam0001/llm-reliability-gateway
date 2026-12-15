"""The token bucket against a real Redis: burst, throttle, refill, isolation, expiry."""

import asyncio

import pytest
from redis.asyncio import Redis

from gateway.limits import Bucket, RateLimiter


@pytest.fixture
def limiter(redis_client: Redis) -> RateLimiter:
    return RateLimiter(redis_client)


async def test_a_burst_up_to_capacity_is_allowed_then_throttled(limiter: RateLimiter) -> None:
    bucket = Bucket(key="rl:a:req", capacity=5, refill_per_s=1.0)

    decisions = [await limiter.acquire(bucket) for _ in range(7)]

    assert [d.allowed for d in decisions] == [True] * 5 + [False] * 2
    assert [d.remaining for d in decisions] == [4, 3, 2, 1, 0, 0, 0]
    assert all(d.limit == 5 for d in decisions)
    refused = decisions[-1]
    # Empty, refilling at 1/s: the next token is (just under) a second away.
    assert 0.9 < refused.retry_after_s <= 1.0
    assert 4.9 < refused.reset_after_s <= 5.0


async def test_an_allowed_request_has_no_retry_after(limiter: RateLimiter) -> None:
    decision = await limiter.acquire(Bucket(key="rl:a:req", capacity=5, refill_per_s=1.0))

    assert decision.retry_after_s == 0
    assert 0.9 < decision.reset_after_s <= 1.0  # one token short of full


async def test_tokens_come_back_at_the_refill_rate(limiter: RateLimiter) -> None:
    bucket = Bucket(key="rl:a:req", capacity=2, refill_per_s=20.0)  # one per 50 ms
    for _ in range(2):
        assert (await limiter.acquire(bucket)).allowed
    assert not (await limiter.acquire(bucket)).allowed

    await asyncio.sleep(0.06)

    assert (await limiter.acquire(bucket)).allowed
    assert not (await limiter.acquire(bucket)).allowed


async def test_a_refusal_takes_nothing(limiter: RateLimiter) -> None:
    """Hammering an empty bucket must not push the next allowed request further away."""
    bucket = Bucket(key="rl:a:req", capacity=1, refill_per_s=20.0)
    await limiter.acquire(bucket)
    for _ in range(10):
        assert not (await limiter.acquire(bucket)).allowed

    await asyncio.sleep(0.06)

    assert (await limiter.acquire(bucket)).allowed


async def test_a_request_can_cost_several_tokens(limiter: RateLimiter) -> None:
    bucket = Bucket(key="rl:a:tok", capacity=10, refill_per_s=1.0)

    assert (await limiter.acquire(bucket, cost=7)).remaining == 3
    refused = await limiter.acquire(bucket, cost=5)

    assert not refused.allowed
    assert refused.remaining == 3  # untouched
    assert 1.9 < refused.retry_after_s <= 2.0  # two more tokens at 1/s


async def test_each_key_has_its_own_bucket(limiter: RateLimiter) -> None:
    mine = Bucket(key="rl:mine:req", capacity=1, refill_per_s=0.01)
    theirs = Bucket(key="rl:theirs:req", capacity=1, refill_per_s=0.01)

    assert (await limiter.acquire(mine)).allowed
    assert not (await limiter.acquire(mine)).allowed

    assert (await limiter.acquire(theirs)).allowed


async def test_an_idle_bucket_expires_once_it_would_be_full(
    limiter: RateLimiter, redis_client: Redis
) -> None:
    bucket = Bucket(key="rl:a:req", capacity=10, refill_per_s=5.0)

    await limiter.acquire(bucket, cost=10)  # empty: full again in 2 s

    ttl_ms = await redis_client.pttl(bucket.key)
    assert 2000 < ttl_ms <= 3000  # time to refill, plus a second's margin


async def test_concurrent_callers_never_share_the_last_token(limiter: RateLimiter) -> None:
    """The script is atomic: 50 simultaneous requests for 10 tokens admit exactly 10."""
    bucket = Bucket(key="rl:a:req", capacity=10, refill_per_s=0.001)

    decisions = await asyncio.gather(*(limiter.acquire(bucket) for _ in range(50)))

    assert sum(d.allowed for d in decisions) == 10
