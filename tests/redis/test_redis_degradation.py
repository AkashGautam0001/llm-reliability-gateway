"""Redis dies under a running gateway: it keeps serving within the local limit, then
hands back to Redis once it returns."""

import asyncio
from collections.abc import AsyncIterator

import httpx2
import pytest
from fastapi import FastAPI
from redis.asyncio import Redis

from gateway.api.dependencies import get_providers
from gateway.main import create_app
from gateway.settings import RateLimitSettings, RedisSettings, Settings
from tests.conftest import skip_auth
from tests.fakes import FakeProvider, closed_port

URL = "/v1/chat/completions"
CHAT = {"model": "fast", "messages": [{"role": "user", "content": "hi"}]}
RPM = 40
RETRY_S = 0.2


@pytest.fixture
async def app(redis_settings: RedisSettings, redis_client: Redis) -> AsyncIterator[FastAPI]:
    settings = Settings(
        _env_file=None,
        env="test",
        redis=redis_settings,
        rate_limit=RateLimitSettings(
            enabled=True, default_rpm=RPM, local_share=0.1, redis_retry_s=RETRY_S
        ),
    )
    app = skip_auth(create_app(settings))
    app.dependency_overrides[get_providers] = lambda: {"mock": FakeProvider()}
    async with app.router.lifespan_context(app):
        yield app


@pytest.fixture
async def client(app: FastAPI) -> AsyncIterator[httpx2.AsyncClient]:
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://testserver") as client:
        yield client


async def cut_redis(app: FastAPI) -> int:
    """Drop the app's Redis connections and point it where nothing answers. Returns the
    real port, to restore."""
    pool = app.state.redis.connection_pool
    port: int = pool.connection_kwargs["port"]
    pool.connection_kwargs["port"] = closed_port()
    await pool.disconnect()
    pool.reset()  # forget the old connections, or they reconnect to the old port
    return port


async def restore_redis(app: FastAPI, port: int) -> None:
    pool = app.state.redis.connection_pool
    pool.connection_kwargs["port"] = port
    await pool.disconnect()
    pool.reset()


async def test_the_gateway_keeps_serving_within_the_local_limit(
    app: FastAPI, client: httpx2.AsyncClient
) -> None:
    before = await client.post(URL, json=CHAT)
    assert before.headers["x-ratelimit-limit"] == str(RPM)  # Redis decided

    await cut_redis(app)
    statuses = [(await client.post(URL, json=CHAT)).status_code for _ in range(6)]

    # A tenth of 40 a minute: this instance admits 4 at once on its own, then refuses.
    assert statuses == [200, 200, 200, 200, 429, 429]
    assert app.state.rate_limiter.local_decisions >= 6


async def test_redis_takes_over_again_once_it_is_back(
    app: FastAPI, client: httpx2.AsyncClient
) -> None:
    port = await cut_redis(app)
    degraded = await client.post(URL, json=CHAT)
    assert degraded.headers["x-ratelimit-limit"] == str(RPM // 10)

    await restore_redis(app, port)
    await asyncio.sleep(RETRY_S + 0.05)  # the breaker's cooldown
    recovered = await client.post(URL, json=CHAT)

    assert recovered.status_code == 200
    assert recovered.headers["x-ratelimit-limit"] == str(RPM)
