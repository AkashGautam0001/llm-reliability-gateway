"""/readyz: 200 when every dependency answers, 503 naming the ones that don't."""

import asyncio
import logging
import socket
import time
from collections.abc import AsyncIterator

import httpx2
import pytest
from fastapi import FastAPI
from pydantic import SecretStr

from gateway.settings import ReadinessSettings, RedisSettings, Settings

TIMEOUT_S = 0.2


async def up() -> None:
    """A dependency that answers."""


async def down() -> None:
    raise ConnectionRefusedError("[Errno 111] Connect call failed ('10.0.0.7', 6379)")


async def hung() -> None:
    await asyncio.sleep(3600)


def closed_port() -> int:
    """A local port nothing listens on: connecting to it is refused."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port: int = sock.getsockname()[1]
    return port


@pytest.fixture
def settings() -> Settings:
    return Settings(
        _env_file=None,
        env="test",
        readiness=ReadinessSettings(timeout_s=TIMEOUT_S),
        redis=RedisSettings(dsn=SecretStr(f"redis://127.0.0.1:{closed_port()}/0")),
    )


@pytest.fixture
async def started(app: FastAPI, client: httpx2.AsyncClient) -> AsyncIterator[FastAPI]:
    """The app, after its lifespan has built the real probes."""
    yield app


async def test_ready_when_every_check_answers(started: FastAPI, client: httpx2.AsyncClient) -> None:
    started.state.readiness_probes = {"postgres": up, "redis": up}

    response = await client.get("/readyz")

    assert response.status_code == 200
    assert response.json() == {"status": "ready", "checks": {"postgres": "ok", "redis": "ok"}}


async def test_not_ready_when_redis_is_down(started: FastAPI, client: httpx2.AsyncClient) -> None:
    """The real Redis probe, against a port where nothing listens."""
    started.state.readiness_probes["postgres"] = up

    response = await client.get("/readyz")

    assert response.status_code == 503
    assert response.json() == {
        "status": "not_ready",
        "checks": {"postgres": "ok", "redis": "failed"},
    }


async def test_a_failed_check_is_logged_without_its_message(
    started: FastAPI, client: httpx2.AsyncClient, caplog: pytest.LogCaptureFixture
) -> None:
    started.state.readiness_probes = {"postgres": up, "redis": down}

    with caplog.at_level(logging.WARNING, logger="gateway.health"):
        response = await client.get("/readyz")

    assert "readiness_check_failed" in caplog.text
    assert "ConnectionRefusedError" in caplog.text
    assert "10.0.0.7" not in caplog.text
    assert "10.0.0.7" not in response.text


async def test_a_hung_check_fails_within_the_timeout(
    started: FastAPI, client: httpx2.AsyncClient
) -> None:
    started.state.readiness_probes = {"postgres": hung, "redis": up}

    began = time.monotonic()
    response = await client.get("/readyz")
    elapsed = time.monotonic() - began

    assert response.status_code == 503
    assert response.json()["checks"] == {"postgres": "failed", "redis": "ok"}
    assert elapsed < TIMEOUT_S + 0.5


async def test_checks_run_concurrently(started: FastAPI, client: httpx2.AsyncClient) -> None:
    """Two hung dependencies cost one timeout, not two."""
    started.state.readiness_probes = {"postgres": hung, "redis": hung}

    began = time.monotonic()
    response = await client.get("/readyz")
    elapsed = time.monotonic() - began

    assert response.json()["checks"] == {"postgres": "failed", "redis": "failed"}
    assert elapsed < 2 * TIMEOUT_S


async def test_readyz_is_documented_with_both_outcomes(client: httpx2.AsyncClient) -> None:
    schema = (await client.get("/openapi.json")).json()

    responses = schema["paths"]["/readyz"]["get"]["responses"]
    assert set(responses) == {"200", "503"}
