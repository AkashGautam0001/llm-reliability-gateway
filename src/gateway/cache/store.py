"""Where cached answers live: Redis, one entry per key, expiring after the alias's TTL.

The cache is an optimisation, never a dependency: when Redis errors or times out, a read
is a miss and a write is skipped, and the request goes on to the provider (fail open). The
worst a broken cache can do is cost what having no cache costs.
"""

from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

from pydantic import TypeAdapter, ValidationError
from redis.asyncio import Redis
from redis.exceptions import RedisError

from gateway.core.logging import get_logger
from gateway.domain import ChatResult

log = get_logger("gateway.cache")


class CacheStatus(StrEnum):
    """What the cache did for a request: the ``X-Cache`` header."""

    HIT = "HIT"  # answered from the cache; nothing was called upstream
    MISS = "MISS"  # eligible but not cached: called upstream, and stored if it succeeded
    BYPASS = "BYPASS"  # not eligible: the cache was neither read nor written
    COALESCED = "COALESCED"  # a miss answered by an identical request's call, in flight


@dataclass(frozen=True, slots=True, kw_only=True)
class CachedCompletion:
    """A finished answer as stored: the result, and the provider that produced it."""

    provider: str
    result: ChatResult


# Pydantic serialises the domain dataclasses directly, nested tuples and enums included,
# and validates them on the way back in, so a corrupt or outdated entry is caught.
_ENTRY = TypeAdapter(CachedCompletion)


def encode(entry: CachedCompletion) -> bytes:
    return _ENTRY.dump_json(entry)


def decode(data: str | bytes) -> CachedCompletion:
    """Raises ``ValidationError`` if ``data`` isn't a valid entry."""
    return _ENTRY.validate_json(data)


class ResponseCache(Protocol):
    """Reads and writes cached answers. Never raises: failures are misses."""

    async def get(self, key: str) -> CachedCompletion | None: ...

    async def put(self, key: str, entry: CachedCompletion, *, ttl_s: int) -> None: ...


class RedisResponseCache:
    """The cache in Redis: ``SET key value EX ttl`` and ``GET key``."""

    def __init__(self, client: Redis) -> None:
        self._client = client

    async def get(self, key: str) -> CachedCompletion | None:
        try:
            data = await self._client.get(key)
        except RedisError as exc:
            log.warning("cache_unavailable", op="get", error_type=type(exc).__name__)
            return None
        if data is None:
            return None
        try:
            return decode(data)
        except ValidationError:
            # Written by an incompatible version, or damaged: a miss, overwritten on store.
            log.warning("cache_entry_invalid", key=key)
            return None

    async def put(self, key: str, entry: CachedCompletion, *, ttl_s: int) -> None:
        try:
            await self._client.set(key, encode(entry), ex=ttl_s)
        except RedisError as exc:
            log.warning("cache_unavailable", op="put", error_type=type(exc).__name__)
