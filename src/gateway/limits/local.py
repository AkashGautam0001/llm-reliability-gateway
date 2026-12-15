"""Rate limits that keep working when Redis doesn't: in memory, per instance.

``LocalRateLimiter`` is the same token bucket as ``lua/token_bucket.lua``, in a dict. It
knows nothing of the other instances, so each one admits its own share: with four
instances behind a load balancer, a key could get four times what one admits.

``DegradingRateLimiter`` is what the gateway uses. It asks Redis, through a circuit
breaker, and falls back to local buckets scaled down to ``share`` of the real limit when
Redis fails or the breaker is open. A stricter limit, not none: the gateway keeps
serving (fail open would admit everything; fail closed would refuse everything), and
the shortfall is the price of not knowing what the other instances admitted.

Why a breaker: a dead Redis costs every call a connect or socket timeout before the
fallback. Once a few calls have failed, the breaker opens and requests go straight to
the local buckets, for free; after a cooldown one probe call checks whether Redis is
back.
"""

import math
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Final

from redis.exceptions import RedisError

from gateway.core.clock import SYSTEM_CLOCK, Clock
from gateway.core.logging import get_logger
from gateway.limits.rate_limiter import Bucket, Decision, Limiter, TokenReservation, check_cost
from gateway.resilience.breaker import BreakerState, CircuitBreaker
from gateway.routing.config import BreakerConfig

log = get_logger("gateway.limits")

# Past this many buckets, those that have refilled (the same as no bucket) are dropped.
MAX_BUCKETS: Final = 10_000


@dataclass(slots=True)
class _State:
    bucket: Bucket
    tokens: float
    at: float  # clock seconds when ``tokens`` was right


class LocalRateLimiter(Limiter):
    """Token buckets in this process's memory. Nothing here awaits, so no lock: the
    event loop runs each method start to finish without another task in between."""

    def __init__(self, *, clock: Clock = SYSTEM_CLOCK, max_buckets: int = MAX_BUCKETS) -> None:
        self._clock = clock
        self._max_buckets = max_buckets
        self._states: dict[str, _State] = {}

    def __len__(self) -> int:
        return len(self._states)

    async def acquire(self, bucket: Bucket, cost: int = 1) -> Decision:
        check_cost(bucket, cost)
        state = self._refilled(bucket)
        allowed = state.tokens >= cost
        retry_after_s = 0.0
        if allowed:
            state.tokens -= cost
        else:
            retry_after_s = (cost - state.tokens) / bucket.refill_per_s
        return Decision(
            allowed=allowed,
            limit=bucket.capacity,
            remaining=max(0, math.floor(state.tokens)),
            retry_after_s=retry_after_s,
            reset_after_s=(bucket.capacity - state.tokens) / bucket.refill_per_s,
        )

    async def adjust(self, bucket: Bucket, delta: int) -> int:
        state = self._refilled(bucket)
        state.tokens = min(bucket.capacity, state.tokens + delta)
        return math.floor(state.tokens)

    def _refilled(self, bucket: Bucket) -> _State:
        """The bucket's state now, refilled since it was last touched (new ones start
        full), and stored."""
        now = self._clock.monotonic()
        state = self._states.get(bucket.key)
        if state is None or state.bucket != bucket:  # new, or its limit changed
            state = _State(bucket, float(bucket.capacity), now)
            if len(self._states) >= self._max_buckets:
                self._prune(now)
            self._states[bucket.key] = state
        else:
            elapsed = max(0.0, now - state.at)
            state.tokens = min(bucket.capacity, state.tokens + elapsed * bucket.refill_per_s)
            state.at = now
        return state

    def _prune(self, now: float) -> None:
        """Drop the full buckets; if that isn't enough, the least recently used half.

        A dropped bucket that wasn't full hands its key a few free tokens: a small
        price, paid only under memory pressure, for memory that stays bounded.
        """
        self._states = {
            key: state
            for key, state in self._states.items()
            if state.tokens + (now - state.at) * state.bucket.refill_per_s < state.bucket.capacity
        }
        if len(self._states) >= self._max_buckets:
            newest = sorted(self._states.items(), key=lambda item: item[1].at)
            self._states = dict(newest[len(newest) // 2 :])


def redis_breaker_config(cooldown_s: float) -> BreakerConfig:
    """Two failed calls in a row open it; one probe after ``cooldown_s`` closes it."""
    return BreakerConfig(
        window=4, min_calls=2, failure_rate=0.5, cooldown_s=cooldown_s, half_open_probes=1
    )


class DegradingRateLimiter(Limiter):
    """Redis while it answers; local buckets, at ``share`` of each limit, while it doesn't.

    Never raises ``RedisError``. ``local_decisions`` counts the calls answered locally:
    while it grows, limits are per instance.
    """

    def __init__(
        self,
        remote: Limiter,
        local: Limiter,
        *,
        share: float,
        cooldown_s: float,
        clock: Clock = SYSTEM_CLOCK,
    ) -> None:
        if not 0 < share <= 1:
            msg = f"share must be in (0, 1], not {share}"
            raise ValueError(msg)
        self._remote = remote
        self._local = local
        self._share = share
        self.breaker = CircuitBreaker(
            redis_breaker_config(cooldown_s), clock=clock, on_change=self._log_change
        )
        self.local_decisions = 0

    def local_bucket(self, bucket: Bucket) -> Bucket:
        """``bucket`` scaled down to this instance's share; never below one token."""
        return Bucket(
            key=bucket.key,
            capacity=max(1, math.floor(bucket.capacity * self._share)),
            refill_per_s=bucket.refill_per_s * self._share,
        )

    async def acquire(self, bucket: Bucket, cost: int = 1) -> Decision:
        local = self.local_bucket(bucket)
        return await self._either(
            lambda: self._remote.acquire(bucket, cost),
            # A cost that fits the real bucket may not fit the share: take a full one.
            lambda: self._local.acquire(local, min(cost, local.capacity)),
        )

    async def reserve(
        self, bucket: Bucket, tokens: int
    ) -> tuple[Decision, TokenReservation | None]:
        # Not Limiter.reserve: the reservation must name whichever limiter granted it.
        return await self._either(
            lambda: self._remote.reserve(bucket, tokens),
            lambda: self._local.reserve(self.local_bucket(bucket), tokens),
        )

    async def adjust(self, bucket: Bucket, delta: int) -> int:
        return await self._either(
            lambda: self._remote.adjust(bucket, delta),
            lambda: self._local.adjust(self.local_bucket(bucket), delta),
        )

    async def _either[T](
        self, remote: Callable[[], Awaitable[T]], local: Callable[[], Awaitable[T]]
    ) -> T:
        permit = self.breaker.try_acquire()
        if permit is None:  # open: Redis is known to be down, don't wait to find out
            self.local_decisions += 1
            return await local()
        try:
            result = await remote()
        except RedisError as exc:
            self.breaker.record_failure(permit)
            log.warning(
                "redis_degraded",
                error_type=type(exc).__name__,
                breaker=self.breaker.state.value,
                local_share=self._share,
            )
            self.local_decisions += 1
            return await local()
        except BaseException:
            # Cancelled, or a bug: says nothing about Redis, but the permit must be
            # given back, or a probe slot stays taken and the breaker never closes.
            self.breaker.record_ignored(permit)
            raise
        self.breaker.record_success(permit)
        return result

    @staticmethod
    def _log_change(old: BreakerState, new: BreakerState) -> None:
        if new is BreakerState.OPEN:
            log.warning("redis_breaker_open", previous=old.value)
        elif new is BreakerState.CLOSED:
            log.info("redis_recovered")
