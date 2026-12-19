"""The database layer without a database: engine settings, schema shape, lifespan wiring."""

import asyncio
import socket
import threading
import time
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession
from sqlalchemy.schema import CreateTable

from gateway.api.dependencies import get_session
from gateway.auth.authenticator import Authenticator
from gateway.db import (
    ApiKey,
    AuditLog,
    Base,
    Tenant,
    create_db_engine,
    create_session_factory,
    ping_database,
)
from gateway.settings import DatabaseSettings


def ddl(model: type[Base]) -> str:
    """The CREATE TABLE statement as our engine would send it to Postgres."""
    dialect = create_db_engine(DatabaseSettings()).dialect
    return str(CreateTable(model.__table__).compile(dialect=dialect))  # type: ignore[arg-type]


def test_engine_uses_asyncpg_and_the_pool_settings() -> None:
    settings = DatabaseSettings(pool_size=3, max_overflow=2, pool_timeout_s=1.5)

    engine = create_db_engine(settings)

    assert engine.dialect.driver == "asyncpg"
    assert engine.pool.size() == 3  # type: ignore[attr-defined]
    assert engine.pool._max_overflow == 2  # type: ignore[attr-defined]
    assert engine.pool._timeout == 1.5  # type: ignore[attr-defined]
    assert engine.pool._pre_ping is True


async def test_a_slow_lookup_of_the_database_holds_up_no_other_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """However many requests want it, the event loop's own lookup threads stay free."""
    threads: list[str] = []

    def slow(*_: object) -> None:
        threads.append(threading.current_thread().name)
        time.sleep(0.3)
        raise socket.gaierror(-2, "Name or service not known")

    monkeypatch.setattr("gateway.names.socket.getaddrinfo", slow)
    dsn = "postgresql+asyncpg://gw:pw@gone:5432/gw"
    engine = create_db_engine(DatabaseSettings(dsn=dsn, pool_size=5))  # type: ignore[arg-type]

    outcomes = await asyncio.gather(
        *(ping_database(engine) for _ in range(5)), return_exceptions=True
    )

    assert {type(outcome) for outcome in outcomes} == {socket.gaierror}
    assert len(threads) == 1  # one lookup, shared by them all...
    assert threads[0].startswith("name-check")  # ...and not on the loop's threads


def test_engine_repr_hides_the_password() -> None:
    dsn = "postgresql+asyncpg://gw:pg-planted@db:5432/gw"
    engine = create_db_engine(DatabaseSettings(dsn=dsn))  # type: ignore[arg-type]

    assert "pg-planted" not in repr(engine)
    assert "pg-planted" not in repr(engine.url)


def test_sessions_keep_attributes_after_commit() -> None:
    factory = create_session_factory(create_db_engine(DatabaseSettings()))

    assert factory.kw["expire_on_commit"] is False


def test_timestamps_are_timezone_aware() -> None:
    assert "created_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL" in ddl(Tenant)
    for column in ("expires_at", "revoked_at", "last_used_at"):
        assert f"{column} TIMESTAMP WITH TIME ZONE," in ddl(ApiKey)


def test_constraints_have_stable_names() -> None:
    assert "CONSTRAINT pk_tenants PRIMARY KEY (id)" in ddl(Tenant)
    assert "CONSTRAINT uq_tenants_name UNIQUE (name)" in ddl(Tenant)
    keys = ddl(ApiKey)
    assert "CONSTRAINT uq_api_keys_prefix UNIQUE (prefix)" in keys
    assert (
        "CONSTRAINT fk_api_keys_tenant_id_tenants FOREIGN KEY(tenant_id) "
        "REFERENCES tenants (id) ON DELETE CASCADE" in keys
    )
    indexes = {index.name for index in ApiKey.__table__.indexes}  # type: ignore[attr-defined]
    assert indexes == {"ix_api_keys_tenant_id"}


def test_api_key_repr_never_shows_the_hash() -> None:
    key = ApiKey(prefix="abc123", key_hash=b"\xde\xad" * 16, name="ci")

    assert "abc123" in repr(key)
    assert "key_hash" not in repr(key)
    assert "dead" not in repr(key)
    assert repr(Tenant(name="acme")).endswith("name='acme')")


def test_audit_log_repr_names_the_action_and_actor() -> None:
    entry = AuditLog(action="key.revoke", actor="cli:alice", details={"prefix": "abc"})

    assert repr(entry).startswith("AuditLog(action='key.revoke', actor='cli:alice'")


async def test_lifespan_creates_the_engine_and_disposes_it(
    app: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    disposed: list[AsyncEngine] = []

    async def spy(self: AsyncEngine) -> None:
        disposed.append(self)

    monkeypatch.setattr(AsyncEngine, "dispose", spy)

    async with app.router.lifespan_context(app):
        engine = app.state.db_engine
        assert engine.dialect.driver == "asyncpg"
        assert disposed == []

    assert disposed == [engine]


async def test_engine_is_disposed_even_if_startup_fails(
    app: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    disposed = []

    def broken_config(*_: object, **__: object) -> None:
        raise RuntimeError("bad routing config")

    async def spy(self: object) -> None:
        disposed.append(True)

    monkeypatch.setattr("gateway.live_config.load_routing_config", broken_config)
    monkeypatch.setattr(AsyncEngine, "dispose", spy)

    with pytest.raises(RuntimeError, match="bad routing config"):
        async with app.router.lifespan_context(app):
            pass  # pragma: no cover

    assert disposed == [True]


async def test_session_dependency_yields_a_session_and_closes_it(app: FastAPI) -> None:
    async with app.router.lifespan_context(app):
        request = SimpleNamespace(app=app)
        sessions = get_session(request)  # type: ignore[arg-type]

        session = await anext(sessions)
        assert isinstance(session, AsyncSession)
        assert session.bind is app.state.db_engine

        with pytest.raises(StopAsyncIteration):
            await anext(sessions)


async def test_lifespan_builds_the_authenticator_and_drains_it_before_the_pool(
    app: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pending last_used_at writes need the pool: they must finish before it closes."""
    order: list[str] = []

    async def drain(self: Authenticator) -> None:
        order.append("authenticator")

    async def dispose(self: AsyncEngine) -> None:
        order.append("engine")

    monkeypatch.setattr(Authenticator, "aclose", drain)
    monkeypatch.setattr(AsyncEngine, "dispose", dispose)

    async with app.router.lifespan_context(app):
        assert isinstance(app.state.authenticator, Authenticator)

    assert order == ["authenticator", "engine"]
