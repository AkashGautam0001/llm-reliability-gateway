"""The response cache on a real Redis: entries stored with their TTL, and a repeat served
from Redis through the app."""

from collections.abc import AsyncIterator

import httpx2
import pytest
from fastapi import FastAPI
from redis.asyncio import Redis

from gateway.api.dependencies import get_providers
from gateway.cache.store import CachedCompletion, RedisResponseCache
from gateway.domain import ChatResult, FinishReason, Usage
from gateway.main import create_app
from gateway.settings import CacheSettings, RedisSettings, Settings
from tests.conftest import TEST_PRINCIPAL, skip_auth
from tests.fakes import FakeProvider

URL = "/v1/chat/completions"
CHAT = {"model": "fast", "messages": [{"role": "user", "content": "hi"}], "temperature": 0}
ENTRY = CachedCompletion(
    provider="mock",
    result=ChatResult(
        model="mock-small-v1", content="4", finish_reason=FinishReason.STOP, usage=Usage(3, 1)
    ),
)


async def test_put_then_get_with_a_ttl(redis_client: Redis) -> None:
    cache = RedisResponseCache(redis_client)

    await cache.put("cache:t:k", ENTRY, ttl_s=60)

    assert await cache.get("cache:t:k") == ENTRY
    assert 0 < await redis_client.ttl("cache:t:k") <= 60
    assert await cache.get("cache:t:other") is None


@pytest.fixture
def provider() -> FakeProvider:
    return FakeProvider(name="mock")


@pytest.fixture
async def client(
    redis_settings: RedisSettings, redis_client: Redis, provider: FakeProvider
) -> AsyncIterator[httpx2.AsyncClient]:
    settings = Settings(
        _env_file=None, env="test", redis=redis_settings, cache=CacheSettings(enabled=True)
    )
    app: FastAPI = skip_auth(create_app(settings))
    app.dependency_overrides[get_providers] = lambda: {"mock": provider}
    transport = httpx2.ASGITransport(app=app)
    async with (
        app.router.lifespan_context(app),
        httpx2.AsyncClient(transport=transport, base_url="http://testserver") as client,
    ):
        yield client


async def test_a_repeat_is_served_from_redis(
    client: httpx2.AsyncClient, provider: FakeProvider, redis_client: Redis
) -> None:
    miss = await client.post(URL, json=CHAT)
    hit = await client.post(URL, json=CHAT)

    assert (miss.headers["x-cache"], hit.headers["x-cache"]) == ("MISS", "HIT")
    assert len(provider.calls) == 1
    assert hit.json()["choices"] == miss.json()["choices"]
    keys = [key async for key in redis_client.scan_iter(f"cache:{TEST_PRINCIPAL.tenant_id}:*")]
    assert len(keys) == 1
    assert 0 < await redis_client.ttl(keys[0]) <= 3600
