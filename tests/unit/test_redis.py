"""The Redis layer without a Redis: client settings, lifespan wiring, the NOSCRIPT fallback."""

import asyncio
import socket
import threading

import pytest
from fastapi import FastAPI
from pydantic import SecretStr
from redis.asyncio import BlockingConnectionPool, Redis
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import NoScriptError
from redis.exceptions import TimeoutError as RedisTimeoutError
from sqlalchemy.ext.asyncio import AsyncEngine

from gateway.redis import LuaScript, create_redis_client
from gateway.settings import RedisSettings


def test_client_uses_a_blocking_pool_with_the_settings() -> None:
    settings = RedisSettings(
        max_connections=7, pool_timeout_s=0.25, connect_timeout_s=0.5, socket_timeout_s=0.1
    )

    pool = create_redis_client(settings).connection_pool

    assert isinstance(pool, BlockingConnectionPool)
    assert pool.max_connections == 7
    assert pool.timeout == 0.25
    kwargs = pool.connection_kwargs
    assert kwargs["socket_connect_timeout"] == 0.5
    assert kwargs["socket_timeout"] == 0.1


def test_client_never_retries_on_its_own() -> None:
    connection = create_redis_client(RedisSettings()).connection_pool.make_connection()

    assert connection.retry.get_retries() == 0


def test_client_owns_its_pool() -> None:
    """So closing the client also closes every pooled connection."""
    assert create_redis_client(RedisSettings()).auto_close_connection_pool is True


def test_client_repr_hides_the_password() -> None:
    settings = RedisSettings(dsn=SecretStr("redis://:redis-planted@cache:6379/0"))

    assert "redis-planted" not in repr(create_redis_client(settings))


@pytest.mark.parametrize("scheme", ["redis", "rediss"])
async def test_a_name_that_is_gone_is_a_connection_error(
    scheme: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def gone(*_: object) -> None:
        raise socket.gaierror(-2, "Name or service not known")

    monkeypatch.setattr("gateway.names.socket.getaddrinfo", gone)
    client = create_redis_client(RedisSettings(dsn=SecretStr(f"{scheme}://gone:6379/0")))

    with pytest.raises(RedisConnectionError, match="Can't look up gone"):
        await client.ping()


async def test_a_slow_lookup_of_redis_holds_up_no_other_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """However many requests want Redis, the event loop's own lookup threads stay free."""
    release = threading.Event()
    threads: list[str] = []

    def slow(*_: object) -> None:
        threads.append(threading.current_thread().name)
        release.wait(5)
        raise socket.gaierror(-2, "Name or service not known")

    monkeypatch.setattr("gateway.names.socket.getaddrinfo", slow)
    settings = RedisSettings(dsn=SecretStr("redis://gone:6379/0"), connect_timeout_s=0.1)
    client = create_redis_client(settings)
    try:
        outcomes = await asyncio.gather(*(client.ping() for _ in range(30)), return_exceptions=True)
    finally:
        release.set()

    assert {type(outcome) for outcome in outcomes} == {RedisTimeoutError}
    assert len(threads) == 1  # one lookup, shared by them all...
    assert threads[0].startswith("name-check")  # ...and not on the loop's threads


async def test_lifespan_creates_the_client_and_closes_it(
    app: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    closed: list[Redis] = []

    async def spy(self: Redis) -> None:
        closed.append(self)

    monkeypatch.setattr(Redis, "aclose", spy)

    async with app.router.lifespan_context(app):
        client = app.state.redis
        assert isinstance(client, Redis)
        assert set(app.state.readiness_probes) == {"postgres", "redis"}
        assert closed == []

    assert closed == [client]


async def test_client_is_closed_even_if_startup_fails(
    app: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    closed = []

    def broken_config(*_: object, **__: object) -> None:
        raise RuntimeError("bad routing config")

    async def spy(self: object) -> None:
        closed.append(True)

    monkeypatch.setattr("gateway.live_config.load_routing_config", broken_config)
    monkeypatch.setattr(Redis, "aclose", spy)

    with pytest.raises(RuntimeError, match="bad routing config"):
        async with app.router.lifespan_context(app):
            pass  # pragma: no cover

    assert closed == [True]


async def test_client_is_closed_even_if_the_database_pool_fails_to_close(
    app: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    closed = []

    async def broken_dispose(self: AsyncEngine) -> None:
        raise RuntimeError("dispose failed")

    async def spy(self: object) -> None:
        closed.append(True)

    monkeypatch.setattr(AsyncEngine, "dispose", broken_dispose)
    monkeypatch.setattr(Redis, "aclose", spy)

    with pytest.raises(RuntimeError, match="dispose failed"):
        async with app.router.lifespan_context(app):
            pass

    assert closed == [True]


# --- LuaScript --------------------------------------------------------------------------------


class ForgetfulRedis:
    """Knows a script only after SCRIPT LOAD, like a Redis that just restarted."""

    def __init__(self) -> None:
        self.scripts: dict[str, str] = {}
        self.calls: list[str] = []

    async def evalsha(self, sha: str, numkeys: int, *keys_and_args: object) -> object:
        self.calls.append("evalsha")
        if sha not in self.scripts:
            raise NoScriptError("NOSCRIPT No matching script.")
        return (numkeys, keys_and_args)

    async def script_load(self, source: str) -> str:
        self.calls.append("script_load")
        sha = LuaScript("any", source).sha
        self.scripts[sha] = source
        return sha


def test_sha_is_the_sha1_redis_uses() -> None:
    # The digest Redis's own documentation gives for this script.
    assert LuaScript("one", "return 1").sha == "e0e1f9fabfc9d4800c877a703b823ac0578ff8db"


def test_repr_names_the_script_not_its_source() -> None:
    script = LuaScript("token_bucket", "return 1")

    assert repr(script) == "LuaScript(name='token_bucket', sha='e0e1f9fabfc9')"


async def test_loads_the_script_once_on_noscript_then_runs_by_digest() -> None:
    script = LuaScript("echo", "return ARGV")
    client = ForgetfulRedis()

    first = await script(client, keys=["k"], args=["a", 1])  # type: ignore[arg-type]
    second = await script(client, keys=["k"], args=["b"])  # type: ignore[arg-type]

    assert first == (1, ("k", "a", 1))
    assert second == (1, ("k", "b"))
    assert client.calls == ["evalsha", "script_load", "evalsha", "evalsha"]
