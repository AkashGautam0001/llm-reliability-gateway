"""A real PostgreSQL, started once per test session in a throwaway container.

Needs Docker. Without it these tests are skipped locally, but fail in CI (where CI is
set), so a broken Docker setup there can never pass silently as "all skipped".
"""

import asyncio
import os
import uuid
from collections.abc import AsyncIterator, Iterator

import pytest
from sqlalchemy import make_url, text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker
from testcontainers.community.postgres import PostgresContainer
from testcontainers.core.docker_client import DockerClient

from gateway.db import Base, create_db_engine, create_session_factory
from gateway.db.migrate import upgrade
from gateway.settings import DatabaseSettings

# Same image as docker-compose.yml, so tests run against what production runs.
POSTGRES_IMAGE = "postgres:17-alpine"


def docker_available() -> bool:
    try:
        DockerClient().client.ping()
    except Exception:  # any failure to reach the daemon means "no Docker"
        return False
    return True


def engine_for(dsn: str) -> AsyncEngine:
    return create_db_engine(DatabaseSettings(dsn=dsn))  # type: ignore[arg-type]


@pytest.fixture(scope="session")
def postgres_dsn() -> Iterator[str]:
    if not docker_available():
        if os.environ.get("CI"):
            pytest.fail("Docker is required for database tests in CI")
        pytest.skip("Docker is not available")
    with PostgresContainer(POSTGRES_IMAGE, driver="asyncpg") as container:
        yield container.get_connection_url()


@pytest.fixture
def empty_database(postgres_dsn: str) -> Iterator[str]:
    """A brand-new, empty database in the shared container; dropped afterwards.

    For tests that migrate up and down: they get a schema of their own, so a failure
    halfway can't leave a broken schema behind for the next test.
    """
    name = f"test_{uuid.uuid4().hex}"

    async def run(statement: str) -> None:
        # CREATE/DROP DATABASE can't run inside a transaction, hence AUTOCOMMIT.
        engine = engine_for(postgres_dsn).execution_options(isolation_level="AUTOCOMMIT")
        try:
            async with engine.connect() as conn:
                await conn.execute(text(statement))
        finally:
            await engine.dispose()

    asyncio.run(run(f'CREATE DATABASE "{name}"'))
    yield make_url(postgres_dsn).set(database=name).render_as_string(hide_password=False)
    asyncio.run(run(f'DROP DATABASE "{name}" WITH (FORCE)'))


@pytest.fixture(scope="session")
def migrated_dsn(postgres_dsn: str) -> str:
    """The container's database with every migration applied, once per session.

    The schema comes from the migrations, not from ``create_all``: the tests then run
    against exactly the schema production gets.
    """
    upgrade(dsn=postgres_dsn)
    return postgres_dsn


@pytest.fixture
async def db_engine(migrated_dsn: str) -> AsyncIterator[AsyncEngine]:
    """An engine on the migrated database, with every table emptied first.

    Function-scoped: asyncpg connections belong to the event loop that opened them, and
    each test runs in its own loop.
    """
    engine = engine_for(migrated_dsn)
    tables = ", ".join(table.name for table in Base.metadata.sorted_tables)
    async with engine.begin() as conn:
        await conn.execute(text(f"TRUNCATE {tables} CASCADE"))
    yield engine
    await engine.dispose()


@pytest.fixture
def sessions(db_engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    return create_session_factory(db_engine)
