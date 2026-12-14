"""Migrations against a real PostgreSQL: they apply, they reverse, and they match the models.

Sync tests on purpose: Alembic's env.py runs its own event loop (``asyncio.run``), which
can't start inside the loop an async test is already running.
"""

import asyncio

import pytest
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from alembic.script import ScriptDirectory
from sqlalchemy import Connection, inspect

from gateway.db import Base
from gateway.db.migrate import alembic_config, downgrade, upgrade
from tests.db.conftest import engine_for


def inspect_db(dsn: str) -> tuple[set[str], str | None, list[object]]:
    """The tables, the current revision, and how the schema differs from the models."""

    def read(conn: Connection) -> tuple[set[str], str | None, list[object]]:
        context = MigrationContext.configure(conn, opts={"compare_type": True})
        tables = set(inspect(conn).get_table_names())
        return tables, context.get_current_revision(), compare_metadata(context, Base.metadata)

    async def run() -> tuple[set[str], str | None, list[object]]:
        engine = engine_for(dsn)
        try:
            async with engine.connect() as conn:
                return await conn.run_sync(read)
        finally:
            await engine.dispose()

    return asyncio.run(run())


def revisions() -> list[str]:
    """Every revision id, oldest first."""
    script = ScriptDirectory.from_config(alembic_config())
    return [rev.revision for rev in reversed(list(script.walk_revisions()))]


def test_upgrade_head_creates_the_schema_the_models_describe(empty_database: str) -> None:
    upgrade(dsn=empty_database)

    tables, current, diff = inspect_db(empty_database)
    assert tables == {"alembic_version", "tenants", "api_keys"}
    assert current == revisions()[-1]
    # If this fails, a model changed without a migration: run `alembic revision --autogenerate`.
    assert diff == []


def test_downgrade_base_removes_everything(empty_database: str) -> None:
    upgrade(dsn=empty_database)

    downgrade("base", dsn=empty_database)

    tables, current, _ = inspect_db(empty_database)
    assert tables == {"alembic_version"}
    assert current is None


@pytest.mark.parametrize("revision", revisions())
def test_each_revision_reverses_cleanly(empty_database: str, revision: str) -> None:
    """The stairway test: up to a revision, one step down, and up again. Catches a
    downgrade that forgets an index or leaves a table behind."""
    upgrade(revision, dsn=empty_database)
    before = inspect_db(empty_database)

    downgrade("-1", dsn=empty_database)
    upgrade(revision, dsn=empty_database)

    assert inspect_db(empty_database)[:2] == before[:2]


def test_without_a_dsn_the_settings_decide(
    empty_database: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The alembic CLI and `python -m gateway.db.migrate` pass no DSN: they must migrate
    the database the gateway itself is configured for."""
    monkeypatch.setenv("GATEWAY_DATABASE__DSN", empty_database)

    upgrade()

    assert inspect_db(empty_database)[1] == revisions()[-1]
