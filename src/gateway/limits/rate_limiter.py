"""A token-bucket rate limiter, one bucket per key, kept in Redis.

A bucket holds up to ``capacity`` tokens and refills at ``refill_per_s``. A request
takes ``cost`` tokens, or is refused if there aren't that many. That allows a burst of
up to ``capacity`` and then a steady ``refill_per_s``.

The read, refill, check and deduct happen in one Lua script (``lua/token_bucket.lua``).
Redis runs a script without interleaving any other command, so two gateway instances
can never both take the last token. Done as separate GET and SET calls from Python,
they could.
"""

import uuid
from dataclasses import dataclass
from importlib.resources import files
from typing import Final

from redis.asyncio import Redis

from gateway.redis import LuaScript

TOKEN_BUCKET: Final = LuaScript(
    "token_bucket",
    files("gateway.limits").joinpath("lua", "token_bucket.lua").read_text(encoding="utf-8"),
)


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


@dataclass(frozen=True, slots=True)
class Decision:
    allowed: bool
    limit: int  # the bucket's capacity
    remaining: int  # whole tokens left after this request
    retry_after_s: float  # until this request's cost would be there; 0 if allowed
    reset_after_s: float  # until the bucket is full again


class RateLimiter:
    def __init__(self, client: Redis) -> None:
        self._client = client

    async def acquire(self, bucket: Bucket, cost: int = 1) -> Decision:
        """Take ``cost`` tokens from ``bucket`` if it has them; say what happened.

        Raises ``redis.exceptions.RedisError`` if Redis can't be reached: what to do
        then (allow, refuse, limit locally) is the caller's policy, not the limiter's.
        """
        if not 1 <= cost <= bucket.capacity:
            # Never true for any wait: the bucket can't ever hold that many tokens.
            msg = f"cost must be between 1 and the bucket's capacity ({bucket.capacity})"
            raise ValueError(msg)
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
