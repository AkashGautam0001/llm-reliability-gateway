"""The Redis stores without a Redis: how cache entries are encoded, and how each store
behaves when Redis is unreachable (the cache hides it, idempotency doesn't)."""

from typing import Any, cast

import pytest
from pydantic import ValidationError
from redis.asyncio import Redis
from redis.exceptions import RedisError

from gateway.cache.store import CachedCompletion, RedisResponseCache, decode, encode
from gateway.domain import ChatResult, FinishReason, ToolCall, Usage
from gateway.idempotency import RedisIdempotencyStore
from gateway.redis import create_redis_client
from gateway.settings import RedisSettings
from tests.fakes import closed_port

ENTRY = CachedCompletion(
    provider="mock",
    result=ChatResult(
        model="mock-small-v1",
        content=None,
        finish_reason=FinishReason.TOOL_CALLS,
        usage=Usage(5, 4, cached_input_tokens=2),
        tool_calls=(ToolCall("c1", "lookup", '{"q": "x"}'), ToolCall("c2", "f", "{")),
        refusal=None,
        provider_response_id="resp_1",
    ),
)


def test_entries_round_trip_exactly() -> None:
    decoded = decode(encode(ENTRY))

    assert decoded == ENTRY
    assert isinstance(decoded.result.finish_reason, FinishReason)
    assert isinstance(decoded.result.tool_calls, tuple)


@pytest.mark.parametrize("data", [b"not json", b"{}", b'{"provider": "mock", "result": {}}'])
def test_invalid_entries_are_rejected(data: bytes) -> None:
    with pytest.raises(ValidationError):
        decode(data)


class StubRedis:
    """Just enough of a Redis client: ``get`` returns ``value``."""

    def __init__(self, value: bytes | None) -> None:
        self.value = value

    async def get(self, key: str) -> bytes | None:
        return self.value


def cache_over(stub: Any) -> RedisResponseCache:
    return RedisResponseCache(cast(Redis, stub))


async def test_a_stored_entry_is_returned() -> None:
    assert await cache_over(StubRedis(encode(ENTRY))).get("k") == ENTRY


async def test_an_absent_entry_is_a_miss() -> None:
    assert await cache_over(StubRedis(None)).get("k") is None


async def test_an_invalid_entry_is_a_miss() -> None:
    assert await cache_over(StubRedis(b'{"provider": 1}')).get("k") is None


async def test_redis_down_is_a_miss_and_a_lost_write() -> None:
    client = create_redis_client(
        RedisSettings.model_validate({"dsn": f"redis://127.0.0.1:{closed_port()}/0"})
    )
    cache = RedisResponseCache(client)
    try:
        assert await cache.get("k") is None
        await cache.put("k", ENTRY, ttl_s=60)  # doesn't raise
    finally:
        await client.aclose()


async def test_the_idempotency_store_raises_when_redis_is_down() -> None:
    """Unlike the cache, it must not hide the failure: idempotency fails closed."""
    client = create_redis_client(
        RedisSettings.model_validate({"dsn": f"redis://127.0.0.1:{closed_port()}/0"})
    )
    store = RedisIdempotencyStore(client)
    try:
        with pytest.raises(RedisError):
            await store.claim("idem:t:k", "claim", ttl_ms=1000)
    finally:
        await client.aclose()
