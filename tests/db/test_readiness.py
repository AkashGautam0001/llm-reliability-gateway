"""The Postgres readiness probe against the real database."""

from sqlalchemy.ext.asyncio import AsyncEngine

from gateway.db import ping_database


async def test_ping_answers(db_engine: AsyncEngine) -> None:
    await ping_database(db_engine)
