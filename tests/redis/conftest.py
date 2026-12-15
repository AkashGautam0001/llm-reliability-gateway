"""A real Redis, started once per test session in a throwaway container.

Needs Docker: skipped without it locally, failed without it in CI (see tests/containers.py).
"""

from collections.abc import AsyncIterator, Iterator

import pytest
from pydantic import SecretStr
from redis.asyncio import Redis
from testcontainers.community.redis import RedisContainer

from gateway.redis import create_redis_client
from gateway.settings import RedisSettings
from tests.containers import require_docker

# Same image as docker-compose.yml, so tests run against what production runs.
REDIS_IMAGE = "redis:7-alpine"


@pytest.fixture(scope="session")
def redis_container() -> Iterator[RedisContainer]:
    require_docker("Redis tests")
    with RedisContainer(REDIS_IMAGE) as container:
        yield container


@pytest.fixture(scope="session")
def redis_settings(redis_container: RedisContainer) -> RedisSettings:
    host = redis_container.get_container_host_ip()
    port = redis_container.get_exposed_port(redis_container.port)
    return RedisSettings(dsn=SecretStr(f"redis://{host}:{port}/0"))


@pytest.fixture
async def redis_client(redis_settings: RedisSettings) -> AsyncIterator[Redis]:
    """A client on an emptied Redis, with its script cache flushed too.

    Function-scoped: a connection belongs to the event loop that opened it, and each
    test runs in its own loop.
    """
    client = create_redis_client(redis_settings)
    await client.flushall()
    await client.script_flush()
    yield client
    await client.aclose()
