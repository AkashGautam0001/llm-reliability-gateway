"""A real PostgreSQL, started once per test session in a throwaway container.

Needs Docker. Without it these tests are skipped locally, but fail in CI (where CI is
set), so a broken Docker setup there can never pass silently as "all skipped".
"""

import os
from collections.abc import AsyncIterator, Iterator

import pytest
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker
from testcontainers.community.postgres import PostgresContainer
from testcontainers.core.docker_client import DockerClient

from gateway.db import Base, create_db_engine, create_session_factory
from gateway.settings import DatabaseSettings

# Same image as docker-compose.yml, so tests run against what production runs.
POSTGRES_IMAGE = "postgres:17-alpine"


def docker_available() -> bool:
    try:
        DockerClient().client.ping()
    except Exception:  # any failure to reach the daemon means "no Docker"
        return False
    return True


@pytest.fixture(scope="session")
def postgres_dsn() -> Iterator[str]:
    if not docker_available():
        if os.environ.get("CI"):
            pytest.fail("Docker is required for database tests in CI")
        pytest.skip("Docker is not available")
    with PostgresContainer(POSTGRES_IMAGE, driver="asyncpg") as container:
        yield container.get_connection_url()


@pytest.fixture
async def db_engine(postgres_dsn: str) -> AsyncIterator[AsyncEngine]:
    """A fresh schema for every test.

    Function-scoped: asyncpg connections belong to the event loop that opened them, and
    each test runs in its own loop. The schema comes from the models for now; migrations
    take over once they exist.
    """
    engine = create_db_engine(DatabaseSettings(dsn=postgres_dsn))  # type: ignore[arg-type]
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
        await conn.run_sync(Base.metadata.create_all)
    yield engine
    await engine.dispose()


@pytest.fixture
def sessions(db_engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    return create_session_factory(db_engine)
