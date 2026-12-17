"""Idempotency records: one per tenant and key, in Redis, at ``idem:{tenant}:{key}``.

A record is either a claim (a request with this key is running) or an answer (it
finished, and here is what it returned). Both carry the fingerprint of the request body,
so the key can't be reused for a different request.

The store moves opaque strings; what they mean is up to ``IdempotencyRecord``. Each step
is one atomic Lua script, so two gateway instances can never both claim a key.
"""

import uuid
from typing import Final, Literal, Protocol

from pydantic import BaseModel, ConfigDict
from redis.asyncio import Redis

from gateway.redis.scripts import LuaScript

KEY_PREFIX: Final = "idem"
IDEM_CLAIM: Final = LuaScript.from_package("gateway.idempotency", "idem_claim")
IDEM_FINISH: Final = LuaScript.from_package("gateway.idempotency", "idem_finish")


def record_key(tenant_id: uuid.UUID, idempotency_key: str) -> str:
    return f"{KEY_PREFIX}:{tenant_id}:{idempotency_key}"


class IdempotencyRecord(BaseModel):
    """What is stored under a key."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    state: Literal["in_progress", "done"]
    fingerprint: str  # SHA-256 of the request body, canonicalised
    owner: str | None = None  # in progress: the request id that holds the claim
    response: str | None = None  # done: the JSON body that was returned


class IdempotencyStore(Protocol):
    """Atomic steps on serialised records. Raises ``RedisError`` when it can't reach Redis."""

    async def claim(self, key: str, record: str, *, ttl_ms: int) -> str | None:
        """Claim ``key`` with ``record``: None if done, else the record already there."""
        ...

    async def finish(self, key: str, claim: str, record: str | None, *, ttl_ms: int) -> bool:
        """Replace this request's ``claim`` with ``record`` (None: delete it). False if the
        claim is no longer there to replace."""
        ...


class RedisIdempotencyStore:
    def __init__(self, client: Redis) -> None:
        self._client = client

    async def claim(self, key: str, record: str, *, ttl_ms: int) -> str | None:
        existing = await IDEM_CLAIM(self._client, keys=[key], args=[record, ttl_ms])
        if existing is None:
            return None
        return existing.decode() if isinstance(existing, bytes) else str(existing)

    async def finish(self, key: str, claim: str, record: str | None, *, ttl_ms: int) -> bool:
        replaced = await IDEM_FINISH(self._client, keys=[key], args=[claim, record or "", ttl_ms])
        return replaced == 1
