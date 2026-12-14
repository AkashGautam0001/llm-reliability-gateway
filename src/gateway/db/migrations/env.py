"""Alembic's entry point: how migrations connect and what they compare against.

The database URL comes from ``config.attributes["dsn"]`` when the caller passes one
(``gateway.db.migrate``, the tests), otherwise from the gateway's own settings, so the
``alembic`` CLI and the app always target the same database. It is never written into
the ini file: a password belongs in the environment, and ``%`` in one would break the
ini file's interpolation.
"""

import asyncio
from logging.config import fileConfig

from alembic import context
from sqlalchemy import pool
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import create_async_engine

from gateway.db import Base
from gateway.settings import get_settings

config = context.config

# Only the `alembic` CLI has an ini file (and its logging setup). `python -m
# gateway.db.migrate` configures the gateway's own logging instead.
if config.config_file_name is not None:
    fileConfig(config.config_file_name, disable_existing_loggers=False)

# Importing gateway.db registers every model on this metadata, which is what
# `alembic revision --autogenerate` diffs the database against.
target_metadata = Base.metadata


def database_url() -> str:
    dsn: str | None = config.attributes.get("dsn")
    return dsn if dsn is not None else get_settings().database.dsn.get_secret_value()


def configure(**kwargs: object) -> None:
    context.configure(
        target_metadata=target_metadata,
        # Also diff column types (VARCHAR(32) -> VARCHAR(64)), not only added/removed columns.
        compare_type=True,
        **kwargs,  # type: ignore[arg-type]
    )


def run_migrations_offline() -> None:
    """``--sql`` mode: print the SQL instead of running it, for review or a DBA."""
    configure(url=database_url(), literal_binds=True, dialect_opts={"paramstyle": "named"})
    with context.begin_transaction():
        context.run_migrations()


def do_run_migrations(connection: Connection) -> None:
    configure(connection=connection)
    with context.begin_transaction():
        context.run_migrations()


async def run_async_migrations() -> None:
    # NullPool: a migration run is one connection, used once. Nothing to keep warm.
    engine = create_async_engine(database_url(), poolclass=pool.NullPool)
    try:
        async with engine.connect() as connection:
            await connection.run_sync(do_run_migrations)
    finally:
        await engine.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    asyncio.run(run_async_migrations())
