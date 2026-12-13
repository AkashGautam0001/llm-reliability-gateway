"""Retries and fallback end to end: the real gateway app in front of two real mock
providers on sockets, a primary and a backup, each with its own faults.

The gateway only knows one mock provider (``mock``), so the second is wired in by
overriding the provider map and the router. Everything else is the shipped request
path: the executor, the adapters, timeouts, headers and the access log.
"""

import io
import json
import logging
from collections.abc import AsyncIterator, Iterator
from typing import Any

import httpx2
import pytest
from fastapi import FastAPI
from pydantic import AnyHttpUrl

from gateway.api.dependencies import get_breakers, get_providers, get_router
from gateway.providers.mock import MockProvider
from gateway.resilience.breaker import BreakerRegistry, BreakerState
from gateway.routing import Router
from gateway.routing.config import BreakerConfig, parse_routing_config
from gateway.settings import MockProviderSettings
from tests.fakes import FakeClock

URL = "/v1/chat/completions"
CHAT: dict[str, Any] = {"model": "fast", "messages": [{"role": "user", "content": "Tell me"}]}
STREAM = {**CHAT, "stream": True}
SHORT = {"connect_s": 1, "ttft_s": 1, "idle_s": 1, "total_s": 2}

ROUTING = {
    "version": 1,
    "aliases": {
        "fast": {
            "candidates": [
                {"provider": "primary", "model": "mock-small", "timeouts": SHORT},
                {"provider": "backup", "model": "mock-small", "timeouts": SHORT},
            ]
        }
    },
    "models": {
        "primary": {"mock-small": {"capabilities": ["streaming"], "context_window": 16000}},
        "backup": {"mock-small": {"capabilities": ["streaming"], "context_window": 16000}},
    },
    # Quick backoff, so the retry before the fallback costs milliseconds.
    "retry": {"max_attempts": 3, "base_s": 0.01, "cap_s": 0.05},
}


@pytest.fixture
async def http_client() -> AsyncIterator[httpx2.AsyncClient]:
    async with httpx2.AsyncClient() as client:
        yield client


@pytest.fixture
def two_providers(
    app: FastAPI, live_url: str, backup_live_url: str, http_client: httpx2.AsyncClient
) -> Iterator[None]:
    def settings(url: str) -> MockProviderSettings:
        return MockProviderSettings(base_url=AnyHttpUrl(f"{url}/v1"))

    providers = {
        "primary": MockProvider(http_client, settings(live_url), name="primary"),
        "backup": MockProvider(http_client, settings(backup_live_url), name="backup"),
    }
    router = Router(parse_routing_config(ROUTING))
    app.dependency_overrides[get_providers] = lambda: providers
    app.dependency_overrides[get_router] = lambda: router
    yield
    app.dependency_overrides.clear()


def admin_for(url: str) -> Iterator[httpx2.Client]:
    with httpx2.Client(base_url=url) as admin:
        admin.delete("/_mock/faults")
        admin.delete("/_mock/stats")
        yield admin
        admin.delete("/_mock/faults")


@pytest.fixture
def primary(live_url: str) -> Iterator[httpx2.Client]:
    yield from admin_for(live_url)


@pytest.fixture
def backup(backup_live_url: str) -> Iterator[httpx2.Client]:
    yield from admin_for(backup_live_url)


@pytest.fixture
def log_buffer(app: FastAPI) -> io.StringIO:
    [handler] = logging.getLogger().handlers
    assert isinstance(handler, logging.StreamHandler)
    buffer = io.StringIO()
    handler.setStream(buffer)
    return buffer


def access_line(buffer: io.StringIO) -> dict[str, Any]:
    [line] = [
        record
        for record in map(json.loads, buffer.getvalue().splitlines())
        if record["logger"] == "gateway.access"
    ]
    return line


def down(admin: httpx2.Client, status: int = 500) -> None:
    admin.put("/_mock/faults", json={"error_rate": 1.0, "error_status": status}).raise_for_status()


pytestmark = pytest.mark.usefixtures("two_providers")


async def test_primary_500_is_served_by_the_fallback(
    client: httpx2.AsyncClient,
    primary: httpx2.Client,
    backup: httpx2.Client,
    log_buffer: io.StringIO,
) -> None:
    down(primary, 500)

    response = await client.post(URL, json=CHAT)

    assert response.status_code == 200, response.text
    assert response.json()["choices"][0]["message"]["content"].startswith("Mock reply to")
    assert response.headers["x-fallback-used"] == "true"
    assert response.headers["x-gateway-provider"] == "backup"
    # The primary, its one retry (the last attempt is kept for the fallback), the backup.
    assert response.headers["x-attempts"] == "3"
    trail = [
        (step["provider"], step["outcome"], step.get("action"), step.get("limit"))
        for step in access_line(log_buffer)["attempt_log"]
    ]
    assert trail == [
        ("primary", "server", "retry", None),
        ("primary", "server", "fallback", "attempts"),
        ("backup", "ok", None, None),
    ]


async def test_a_streamed_request_falls_back_before_the_first_token(
    client: httpx2.AsyncClient, primary: httpx2.Client, backup: httpx2.Client
) -> None:
    down(primary, 503)

    async with client.stream("POST", URL, json=STREAM) as response:
        assert response.status_code == 200
        assert response.headers["x-fallback-used"] == "true"
        assert response.headers["x-gateway-provider"] == "backup"
        events = [line async for line in response.aiter_lines() if line.startswith("data: ")]

    assert events[-1] == "data: [DONE]"
    assert backup.get("/_mock/stats").json()["completed"] == 1


async def test_a_bad_request_is_not_sent_to_the_fallback(
    client: httpx2.AsyncClient, primary: httpx2.Client, backup: httpx2.Client
) -> None:
    down(primary, 400)

    response = await client.post(URL, json=CHAT)

    assert response.status_code == 400
    assert response.headers["x-attempts"] == "1"
    assert response.headers["x-fallback-used"] == "false"


async def test_when_everything_is_down_the_last_error_is_reported(
    client: httpx2.AsyncClient, primary: httpx2.Client, backup: httpx2.Client
) -> None:
    down(primary, 500)
    down(backup, 503)

    response = await client.post(URL, json=CHAT)

    assert response.status_code == 502
    assert response.json()["error"]["code"] == "upstream_error"
    assert response.headers["x-attempts"] == "3"
    assert response.headers["x-gateway-provider"] == "backup"


async def test_a_stream_cut_after_the_first_token_is_never_spliced(
    client: httpx2.AsyncClient,
    primary: httpx2.Client,
    backup: httpx2.Client,
    log_buffer: io.StringIO,
) -> None:
    """Once the client has part of the primary's answer, a failure is reported in the
    stream: no fallback, no output from the backup, no [DONE]."""
    primary.put("/_mock/faults", json={"cut_after_chunks": 3}).raise_for_status()

    async with client.stream("POST", URL, json=STREAM) as response:
        assert response.status_code == 200  # committed: the status was already sent
        assert response.headers["x-gateway-provider"] == "primary"
        events = [line async for line in response.aiter_lines() if line.startswith("data: ")]

    payloads = [json.loads(event.removeprefix("data: ")) for event in events]
    content = [p for p in payloads if "choices" in p]
    assert content  # the primary's first chunks reached the client
    assert all(p["model"] == "mock-small" for p in content)
    error = payloads[-1]["error"]
    assert (error["type"], error["code"], error["retryable"]) == (
        "api_error",
        "upstream_error",
        True,
    )
    assert error["request_id"] == response.headers["x-request-id"]
    assert "data: [DONE]" not in events
    # The backup never saw the request: nothing was spliced on.
    assert backup.get("/_mock/stats").json()["started"] == 0
    assert primary.get("/_mock/stats").json()["cut"] == 1

    records = [json.loads(line) for line in log_buffer.getvalue().splitlines()]
    [cut] = [r for r in records if r["event"] == "upstream_stream_cut"]
    assert cut["provider"] == "primary"
    assert cut["chunks_received"] >= 1
    access = access_line(log_buffer)
    assert access["stream_outcome"] == "upstream_error:upstream_error"
    assert access["fallback_used"] is False
    assert [(s["provider"], s["action"], s["reason"]) for s in access["attempt_log"]] == [
        ("primary", "fail", "after_first_token")
    ]


# --- circuit breakers ----------------------------------------------------------------------------

# Opens after 4 failures out of the last 4 calls: two requests to a dead primary (each
# tries it twice: the first attempt and one retry).
SMALL_BREAKER = BreakerConfig(window=4, min_calls=4, cooldown_s=30, half_open_probes=1)


@pytest.fixture
def breaker_clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def breakers(app: FastAPI, breaker_clock: FakeClock) -> BreakerRegistry:
    registry = BreakerRegistry(SMALL_BREAKER, clock=breaker_clock)
    app.dependency_overrides[get_breakers] = lambda: registry
    return registry  # two_providers clears the override


async def trip_primary(client: httpx2.AsyncClient, primary: httpx2.Client) -> None:
    down(primary, 500)
    for _ in range(2):
        response = await client.post(URL, json=CHAT)
        assert response.headers["x-attempts"] == "3"  # primary, its retry, the backup


async def test_after_the_primary_fails_requests_go_straight_to_the_fallback(
    client: httpx2.AsyncClient,
    primary: httpx2.Client,
    backup: httpx2.Client,
    breakers: BreakerRegistry,
) -> None:
    await trip_primary(client, primary)
    assert breakers.states()[("primary", "mock-small")] is BreakerState.OPEN
    primary.delete("/_mock/stats")

    async with client.stream("POST", URL, json=STREAM) as response:
        assert response.status_code == 200
        assert response.headers["x-attempts"] == "1"
        assert response.headers["x-fallback-used"] == "true"
        assert response.headers["x-gateway-provider"] == "backup"
        await response.aread()

    assert primary.get("/_mock/stats").json()["started"] == 0  # not even tried
    assert backup.get("/_mock/stats").json()["completed"] == 1


async def test_the_skip_is_in_the_attempt_log(
    client: httpx2.AsyncClient,
    primary: httpx2.Client,
    backup: httpx2.Client,
    breakers: BreakerRegistry,
    log_buffer: io.StringIO,
) -> None:
    await trip_primary(client, primary)
    log_buffer.seek(0)
    log_buffer.truncate()

    response = await client.post(URL, json=CHAT)

    assert response.status_code == 200
    trail = [
        (step["provider"], step["outcome"], step.get("reason"), step["breaker"])
        for step in access_line(log_buffer)["attempt_log"]
    ]
    assert trail == [
        ("primary", "skipped", "breaker_open", "open"),
        ("backup", "ok", None, "closed"),
    ]


async def test_when_every_breaker_is_open_the_gateway_answers_503_at_once(
    client: httpx2.AsyncClient,
    primary: httpx2.Client,
    backup: httpx2.Client,
    breakers: BreakerRegistry,
    breaker_clock: FakeClock,
) -> None:
    down(primary, 500)
    down(backup, 500)
    # Each request: primary, its retry, then the backup (which fails with nothing left).
    for _ in range(4):
        await client.post(URL, json=CHAT)
    assert set(breakers.states().values()) == {BreakerState.OPEN}
    breaker_clock.advance(10)

    response = await client.post(URL, json=CHAT)

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "all_providers_unavailable"
    assert "x-attempts" not in response.headers  # nothing was called upstream
    # The primary opened first, so its cooldown ends first: within 20 s of the 30.
    assert response.headers["retry-after"] == "20"


async def test_a_recovered_primary_gets_traffic_back_after_the_cooldown(
    client: httpx2.AsyncClient,
    primary: httpx2.Client,
    backup: httpx2.Client,
    breakers: BreakerRegistry,
    breaker_clock: FakeClock,
) -> None:
    await trip_primary(client, primary)
    primary.delete("/_mock/faults")  # healthy again, but the breaker doesn't know yet
    assert (await client.post(URL, json=CHAT)).headers["x-gateway-provider"] == "backup"

    breaker_clock.advance(30)
    response = await client.post(URL, json=CHAT)

    assert response.headers["x-gateway-provider"] == "primary"  # the probe
    assert response.headers["x-fallback-used"] == "false"
    assert breakers.states()[("primary", "mock-small")] is BreakerState.CLOSED
