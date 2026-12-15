"""A token-bucket rate limiter, one bucket per key, kept in Redis.

A bucket holds up to ``capacity`` tokens and refills at ``refill_per_s``. A request
takes ``cost`` tokens, or is refused if there aren't that many. That allows a burst of
up to ``capacity`` and then a steady ``refill_per_s``.

The read, refill, check and deduct happen in one Lua script (``lua/token_bucket.lua``).
Redis runs a script without interleaving any other command, so two gateway instances
can never both take the last token. Done as separate GET and SET calls from Python,
they could.

The same buckets meter tokens per minute: ``reserve`` takes an estimate before the call,
and ``TokenReservation.settle`` corrects it to the provider's count afterwards.

``Limiter`` is what the rest of the gateway sees. ``RateLimiter`` keeps the buckets in
Redis; ``LocalRateLimiter`` (``limits/local.py``) in memory, for when Redis is down.
"""

import asyncio
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass
from importlib.resources import files
from typing import Final

from redis.asyncio import Redis
from redis.exceptions import RedisError

from gateway.core.logging import get_logger
from gateway.redis import LuaScript


def _script(name: str) -> LuaScript:
    return LuaScript(
        name, files("gateway.limits").joinpath("lua", f"{name}.lua").read_text(encoding="utf-8")
    )


TOKEN_BUCKET: Final = _script("token_bucket")
TOKEN_ADJUST: Final = _script("token_adjust")

log = get_logger("gateway.limits")


@dataclass(frozen=True, slots=True)
class Bucket:
    key: str  # the Redis key
    capacity: int
    refill_per_s: float

    def __post_init__(self) -> None:
        if self.capacity < 1 or self.refill_per_s <= 0:
            msg = f"a bucket needs capacity >= 1 and a positive refill rate, not {self}"
            raise ValueError(msg)

    @classmethod
    def requests_per_minute(cls, key_id: uuid.UUID, rpm: int) -> "Bucket":
        """A key's request bucket: a full minute's worth as the burst, refilled evenly.

        A key allowed 60 a minute may send 60 at once, then one a second; over any
        minute it never gets more than twice its limit, and over a long run exactly it.
        """
        return cls(key=f"rl:{key_id}:req", capacity=rpm, refill_per_s=rpm / 60)

    @classmethod
    def tokens_per_minute(cls, key_id: uuid.UUID, tpm: int) -> "Bucket":
        """A key's token bucket: like its request bucket, counted in model tokens."""
        return cls(key=f"rl:{key_id}:tok", capacity=tpm, refill_per_s=tpm / 60)


@dataclass(frozen=True, slots=True)
class Decision:
    allowed: bool
    limit: int  # the bucket's capacity
    remaining: int  # whole tokens left after this request
    retry_after_s: float  # until this request's cost would be there; 0 if allowed
    reset_after_s: float  # until the bucket is full again


class Limiter(ABC):
    """Token buckets: take tokens now, give some back (or take more) later."""

    @abstractmethod
    async def acquire(self, bucket: Bucket, cost: int = 1) -> Decision:
        """Take ``cost`` tokens from ``bucket`` if it has them; say what happened."""

    @abstractmethod
    async def adjust(self, bucket: Bucket, delta: int) -> int:
        """Give ``delta`` tokens back to ``bucket`` (or take them, if negative), up to its
        capacity. Returns the tokens it now holds; negative while it is in debt."""

    async def reserve(
        self, bucket: Bucket, tokens: int
    ) -> "tuple[Decision, TokenReservation | None]":
        """Take an estimated ``tokens`` from ``bucket`` before a call; settle it after.

        Returns the decision and, if allowed, the reservation to settle. A request
        bigger than the whole bucket reserves the whole bucket: it waits for a full one,
        then the settlement charges the rest as debt. Refusing it would refuse it
        forever, whatever the key's real usage.
        """
        cost = max(1, min(tokens, bucket.capacity))
        decision = await self.acquire(bucket, cost)
        if not decision.allowed:
            return decision, None
        return decision, TokenReservation(self, bucket, cost)


def check_cost(bucket: Bucket, cost: int) -> None:
    if not 1 <= cost <= bucket.capacity:
        # Never true for any wait: the bucket can't ever hold that many tokens.
        msg = f"cost must be between 1 and the bucket's capacity ({bucket.capacity})"
        raise ValueError(msg)


class RateLimiter(Limiter):
    """The buckets in Redis, shared by every gateway instance.

    Raises ``redis.exceptions.RedisError`` if Redis can't be reached: what to do then
    (allow, refuse, limit locally) is the caller's policy, not this limiter's.
    """

    def __init__(self, client: Redis) -> None:
        self._client = client

    async def acquire(self, bucket: Bucket, cost: int = 1) -> Decision:
        check_cost(bucket, cost)
        reply = await TOKEN_BUCKET(
            self._client,
            keys=[bucket.key],
            args=[bucket.capacity, bucket.refill_per_s, cost],
        )
        match reply:
            case [int(allowed), int(remaining), int(retry_after_ms), int(reset_ms)]:
                pass
            case _:  # pragma: no cover - only if the script and this code disagree
                msg = f"unexpected reply from {TOKEN_BUCKET!r}: {reply!r}"
                raise RuntimeError(msg)
        return Decision(
            allowed=bool(allowed),
            limit=bucket.capacity,
            remaining=remaining,
            retry_after_s=retry_after_ms / 1000,
            reset_after_s=reset_ms / 1000,
        )

    async def adjust(self, bucket: Bucket, delta: int) -> int:
        reply = await TOKEN_ADJUST(
            self._client, keys=[bucket.key], args=[bucket.capacity, bucket.refill_per_s, delta]
        )
        if not isinstance(reply, int):  # pragma: no cover - only if script and code disagree
            msg = f"unexpected reply from {TOKEN_ADJUST!r}: {reply!r}"
            raise RuntimeError(msg)
        return reply


# Settlements still running after the request that started them was cancelled. Held here
# so they aren't garbage-collected mid-flight (the event loop keeps only weak references).
_settling: set[asyncio.Task[int | None]] = set()


class TokenReservation:
    """Tokens taken from a bucket on an estimate, to be squared with what was used.

    Estimate, then correct: before the call only an estimate exists (prompt plus the
    reply's ``max_tokens``); after it, the provider's count. ``settle`` gives back what
    was reserved and not used, or takes the overrun, so that over time the bucket is
    charged exactly what the key used.

    ``limiter`` is the one that granted it: a reservation taken locally while Redis was
    down is settled locally, even if Redis is back by then.
    """

    def __init__(self, limiter: Limiter, bucket: Bucket, reserved: int) -> None:
        self.limiter = limiter
        self.bucket = bucket
        self.reserved = reserved
        self.settled = False

    def __repr__(self) -> str:
        return f"TokenReservation({self.bucket.key!r}, reserved={self.reserved})"

    async def settle(self, used: int) -> int | None:
        """Charge ``used`` tokens in place of the reservation. Only the first call counts.

        ``used=0`` releases the reservation entirely: a call that failed before the
        provider generated anything.

        Returns the tokens the bucket holds afterwards, or None if that isn't known (an
        exact estimate, needing no round-trip; a second call; Redis refusing).

        Never raises for Redis: an unsettled reservation over-charges the key only until
        the bucket refills, which costs less than failing a request that has already
        been served. And the settlement is shielded: a request cancelled meanwhile (its
        client left) still has its tokens squared.
        """
        if self.settled:
            return None
        self.settled = True
        delta = self.reserved - used
        if delta == 0:
            return None
        task = asyncio.create_task(self._adjust(delta))
        _settling.add(task)
        task.add_done_callback(_settling.discard)
        return await asyncio.shield(task)

    async def _adjust(self, delta: int) -> int | None:
        try:
            return await self.limiter.adjust(self.bucket, delta)
        except RedisError as exc:
            log.warning(
                "token_settle_failed",
                bucket=self.bucket.key,
                delta=delta,
                error_type=type(exc).__name__,
            )
            return None
