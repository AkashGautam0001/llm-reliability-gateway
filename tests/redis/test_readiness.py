"""/readyz against a real Redis: ready while it answers, not ready while it hangs."""

from collections.abc import AsyncIterator

import httpx2
import pytest
from redis.asyncio import Redis
from testcontainers.community.redis import RedisContainer

from gateway.main import create_app
from gateway.redis import ping_redis
from gateway.settings import ReadinessSettings, RedisSettings, Settings
from tests.conftest import skip_auth


async def postgres_up() -> None:
    """Postgres is someone else's test: here it always answers."""


@pytest.fixture
def settings(redis_settings: RedisSettings) -> Settings:
    return Settings(
        _env_file=None,
        env="test",
        redis=redis_settings,
        readiness=ReadinessSettings(timeout_s=0.5),
    )


@pytest.fixture
async def client(settings: Settings) -> AsyncIterator[httpx2.AsyncClient]:
    app = skip_auth(create_app(settings))
    transport = httpx2.ASGITransport(app=app)
    async with (
        app.router.lifespan_context(app),
        httpx2.AsyncClient(transport=transport, base_url="http://testserver") as client,
    ):
        app.state.readiness_probes["postgres"] = postgres_up
        yield client


async def test_ping_answers(redis_client: Redis) -> None:
    await ping_redis(redis_client)


async def test_ready_while_redis_answers(client: httpx2.AsyncClient) -> None:
    response = await client.get("/readyz")

    assert response.status_code == 200
    assert response.json() == {"status": "ready", "checks": {"postgres": "ok", "redis": "ok"}}


async def test_not_ready_while_redis_hangs(
    client: httpx2.AsyncClient, redis_container: RedisContainer
) -> None:
    """A paused container keeps its port open but never answers: the worst kind of down."""
    container = redis_container.get_wrapped_container()
    container.pause()
    try:
        response = await client.get("/readyz")
    finally:
        container.unpause()

    assert response.status_code == 503
    assert response.json() == {
        "status": "not_ready",
        "checks": {"postgres": "ok", "redis": "failed"},
    }
    assert (await client.get("/readyz")).status_code == 200  # back once Redis is
