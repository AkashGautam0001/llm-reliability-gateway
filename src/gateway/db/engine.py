"""The async engine (a connection pool) and the session factory built on it.

Both are created once, in the app's lifespan. An engine per request would open a new
connection pool, and a TCP plus auth handshake, for every call.
"""

from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from gateway.settings import DatabaseSettings


def create_db_engine(settings: DatabaseSettings) -> AsyncEngine:
    """Build the engine. Lazy: no connection is opened until the first query."""
    return create_async_engine(
        settings.dsn.get_secret_value(),
        pool_size=settings.pool_size,
        max_overflow=settings.max_overflow,
        # Waiting longer than this for a free connection raises instead of queueing
        # forever: a saturated pool must surface as an error, not as hung requests.
        pool_timeout=settings.pool_timeout_s,
        # Check a pooled connection before handing it out, so a Postgres restart costs
        # one cheap round-trip rather than an error on the next request.
        pool_pre_ping=True,
    )


def create_session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    # expire_on_commit=False: after a commit, attributes stay readable. With the default,
    # reading one would trigger a lazy refresh, which async sessions can't do implicitly.
    return async_sessionmaker(engine, expire_on_commit=False)


async def ping_database(engine: AsyncEngine) -> None:
    """Raise unless Postgres answers a trivial query. The readiness probe for Postgres."""
    async with engine.connect() as conn:
        await conn.execute(text("SELECT 1"))
