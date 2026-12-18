"""Usage events on a real Redis stream: one entry per chat request, answered, failed or
served from the cache; the stream trimmed; and Redis being down costs the request
nothing."""

from collections.abc import AsyncIterator

import httpx2
import pytest
from fastapi import FastAPI
from pydantic import SecretStr
from redis.asyncio import Redis

from gateway.api.dependencies import get_providers
from gateway.domain import ErrorCategory, ProviderError
from gateway.main import create_app
from gateway.settings import CacheSettings, RedisSettings, Settings, UsageSettings
from gateway.usage import RedisUsagePublisher, UsageEvent
from tests.conftest import TEST_PRINCIPAL, skip_auth
from tests.fakes import FakeProvider
from tests.unit.test_usage_events import EVENT

URL = "/v1/chat/completions"
STREAM = "usage:events"
CHAT = {"model": "fast", "messages": [{"role": "user", "content": "hi"}], "temperature": 0}


@pytest.fixture
def provider() -> FakeProvider:
    return FakeProvider(name="mock")


async def serve(app: FastAPI, provider: FakeProvider) -> AsyncIterator[httpx2.AsyncClient]:
    app.dependency_overrides[get_providers] = lambda: {"mock": provider}
    transport = httpx2.ASGITransport(app=app)
    async with (
        app.router.lifespan_context(app),
        httpx2.AsyncClient(transport=transport, base_url="http://testserver") as client,
    ):
        yield client


@pytest.fixture
def app(redis_settings: RedisSettings) -> FastAPI:
    settings = Settings(
        _env_file=None,
        env="test",
        redis=redis_settings,
        cache=CacheSettings(enabled=True),
        usage=UsageSettings(enabled=True, stream=STREAM),
    )
    return skip_auth(create_app(settings))


@pytest.fixture
async def client(
    app: FastAPI, redis_client: Redis, provider: FakeProvider
) -> AsyncIterator[httpx2.AsyncClient]:
    async for client in serve(app, provider):
        yield client


async def stream_events(app: FastAPI, redis_client: Redis) -> list[UsageEvent]:
    publisher: RedisUsagePublisher = app.state.usage_publisher
    await publisher.drain()  # the sends run after each response, in the background
    return [UsageEvent.from_fields(fields) for _, fields in await redis_client.xrange(STREAM)]


async def test_each_request_adds_one_event_answered_failed_or_cached(
    app: FastAPI, client: httpx2.AsyncClient, provider: FakeProvider, redis_client: Redis
) -> None:
    miss = await client.post(URL, json=CHAT)
    hit = await client.post(URL, json=CHAT)
    provider.error = ProviderError(ErrorCategory.BAD_REQUEST, "no", provider="mock", status=400)
    failed = await client.post(URL, json=CHAT | {"temperature": 1})

    assert [r.status_code for r in (miss, hit, failed)] == [200, 200, 400]
    events = await stream_events(app, redis_client)
    assert [(e.status, e.cache_status, e.error_code) for e in events] == [
        (200, "MISS", None),
        (200, "HIT", None),
        (400, "BYPASS", "invalid_request"),
    ]
    assert [e.request_id for e in events] == [
        r.headers["x-request-id"] for r in (miss, hit, failed)
    ]
    assert {e.tenant_id for e in events} == {TEST_PRINCIPAL.tenant_id}
    assert len({e.id for e in events}) == 3
    assert app.state.usage_publisher.stats.published == 3


async def test_a_stream_adds_its_event_once_it_has_ended(
    app: FastAPI, client: httpx2.AsyncClient, redis_client: Redis
) -> None:
    response = await client.post(URL, json=CHAT | {"stream": True})

    assert response.status_code == 200
    (event,) = await stream_events(app, redis_client)
    assert event.stream
    assert (event.input_tokens, event.output_tokens) == (5, 4)
    assert event.ttft_ms is not None


async def test_the_stream_is_trimmed_to_about_its_cap(redis_client: Redis) -> None:
    publisher = RedisUsagePublisher(redis_client, stream=STREAM, max_len=100, max_pending=1000)

    # In batches: a thousand sends at once would queue for the pool's connections, and on
    # a busy machine some would time out waiting. That is the backlog's test, not this.
    for _ in range(20):
        for _ in range(50):
            publisher.publish(EVENT)
        await publisher.drain()

    # Approximate trimming removes whole internal nodes (100 entries each by default),
    # so the stream stays near the cap, never far past it.
    assert publisher.stats.published == 1000
    assert 100 <= await redis_client.xlen(STREAM) < 300


async def test_with_redis_down_requests_are_served_and_events_counted_lost(
    provider: FakeProvider,
) -> None:
    # Nothing listens on port 1: every connection is refused at once.
    down = RedisSettings(dsn=SecretStr("redis://127.0.0.1:1/0"))
    settings = Settings(
        _env_file=None,
        env="test",
        redis=down,
        budgets={"enabled": False},  # they fail closed, and would refuse the request
        usage=UsageSettings(enabled=True, stream=STREAM),
    )
    app = skip_auth(create_app(settings))

    async for client in serve(app, provider):
        response = await client.post(URL, json=CHAT)
        publisher: RedisUsagePublisher = app.state.usage_publisher
        await publisher.drain()

        assert response.status_code == 200
        assert (publisher.stats.published, publisher.stats.failed) == (0, 1)
