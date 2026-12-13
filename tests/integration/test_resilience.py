"""Resilience end to end: every failure we plan for, through the whole request path.

The real gateway app in front of two real mock providers on sockets, ``primary`` and
``backup``. Every resilience piece is wired as production wires it: retries with
backoff, fallback, layered timeouts, circuit breakers, retry budgets and bulkheads,
all built from one routing config (``ROUTING``) instead of a mix of defaults. Only the
provider map is swapped, because the shipped gateway knows a single mock.

Faults are the mock's named scenarios (``POST /_mock/scenario``), the same catalogue the
chaos suite will use. Each test switches one or both mocks into a scenario and checks
what a client sees: the status, which provider answered, how many attempts it took, and
how long it took. The timeouts here are short, so the whole suite runs in seconds while
the mocks would stall for much longer.
"""

import asyncio
import json
import time
from collections.abc import AsyncIterator, Iterator
from typing import Any

import httpx2
import pytest
from fastapi import FastAPI
from pydantic import AnyHttpUrl

from gateway.api.dependencies import (
    get_breakers,
    get_bulkheads,
    get_providers,
    get_retry_budgets,
    get_router,
)
from gateway.core.deadline import DEADLINE_HEADER
from gateway.providers.mock import MockProvider
from gateway.resilience.breaker import BreakerRegistry
from gateway.resilience.bulkhead import Bulkheads
from gateway.resilience.retry_budget import RetryBudgets
from gateway.routing import Router
from gateway.routing.config import RoutingConfig, parse_routing_config
from gateway.settings import MockProviderSettings

URL = "/v1/chat/completions"
CHAT: dict[str, Any] = {"model": "chat", "messages": [{"role": "user", "content": "Tell me"}]}
STREAM: dict[str, Any] = {**CHAT, "stream": True}

TOTAL_S = 0.6
TTFT_S = 0.4
TIMEOUTS = {"connect_s": 0.3, "ttft_s": TTFT_S, "idle_s": 0.4, "total_s": TOTAL_S}
MAX_RETRY_AFTER_S = 1.5  # retry.cap_s: the longest Retry-After worth waiting for
SPEC = {"mock-small": {"capabilities": ["streaming"], "context_window": 16000}}
# How late something may finish and still count as on time: scheduling, local HTTP round
# trips and the Windows timer tick (see python-concepts.md).
SLACK_S = 0.5

ROUTING: dict[str, Any] = {
    "version": 1,
    "aliases": {
        "chat": {
            "candidates": [
                {"provider": "primary", "model": "mock-small", "timeouts": TIMEOUTS},
                {"provider": "backup", "model": "mock-small", "timeouts": TIMEOUTS},
            ]
        }
    },
    "models": {"primary": SPEC, "backup": SPEC},
    "retry": {"max_attempts": 3, "base_s": 0.01, "cap_s": MAX_RETRY_AFTER_S},
    # Opens after 4 failures in the last 4 calls: two requests' worth against a dead
    # primary. A long cooldown, so nothing closes while a test runs.
    "breaker": {"window": 4, "min_calls": 4, "cooldown_s": 30, "half_open_probes": 1},
    "bulkhead": {"max_concurrent": 8, "max_wait_s": 0.05},
}


# --- the gateway and its two providers ------------------------------------------------------------


@pytest.fixture
async def upstream_client() -> AsyncIterator[httpx2.AsyncClient]:
    async with httpx2.AsyncClient() as client:
        yield client


@pytest.fixture
def config() -> RoutingConfig:
    return parse_routing_config(ROUTING, known_providers={"primary", "backup"})


@pytest.fixture(autouse=True)
def wired(
    app: FastAPI,
    config: RoutingConfig,
    live_url: str,
    backup_live_url: str,
    upstream_client: httpx2.AsyncClient,
) -> Iterator[None]:
    """Everything the lifespan would build from ``config``, fresh for each test."""

    def mock(name: str, url: str) -> MockProvider:
        settings = MockProviderSettings(base_url=AnyHttpUrl(f"{url}/v1"))
        return MockProvider(upstream_client, settings, name=name)

    providers = {"primary": mock("primary", live_url), "backup": mock("backup", backup_live_url)}
    router = Router(config)
    breakers = BreakerRegistry(config.breaker)
    budgets = RetryBudgets(config.retry)
    bulkheads = Bulkheads(config.bulkhead)
    app.dependency_overrides.update(
        {
            get_providers: lambda: providers,
            get_router: lambda: router,
            get_breakers: lambda: breakers,
            get_retry_budgets: lambda: budgets,
            get_bulkheads: lambda: bulkheads,
        }
    )
    yield
    app.dependency_overrides.clear()


def admin(url: str) -> Iterator[httpx2.Client]:
    with httpx2.Client(base_url=url) as client:
        client.delete("/_mock/scenario")
        client.delete("/_mock/stats")
        yield client
        client.delete("/_mock/scenario")


@pytest.fixture
def primary(live_url: str) -> Iterator[httpx2.Client]:
    yield from admin(live_url)


@pytest.fixture
def backup(backup_live_url: str) -> Iterator[httpx2.Client]:
    yield from admin(backup_live_url)


def scenario(mock: httpx2.Client, name: str) -> None:
    mock.post("/_mock/scenario", json={"name": name}).raise_for_status()


class Outcome:
    """What a client saw: the response, its full body, and how long it all took."""

    def __init__(self, response: httpx2.Response, body: bytes, elapsed_s: float) -> None:
        self.response = response
        self.status = response.status_code
        self.body = body
        self.elapsed_s = elapsed_s

    def header(self, name: str) -> str | None:
        return self.response.headers.get(name)

    @property
    def served_by(self) -> str | None:
        return self.header("x-gateway-provider")

    @property
    def attempts(self) -> int:
        return int(self.header("x-attempts") or 0)

    @property
    def error_code(self) -> str:
        return str(json.loads(self.body)["error"]["code"])

    def events(self) -> list[str]:
        lines = self.body.decode().splitlines()
        return [line.removeprefix("data: ") for line in lines if line.startswith("data: ")]


async def call(
    client: httpx2.AsyncClient, body: dict[str, Any], *, deadline_s: float | None = None
) -> Outcome:
    """Send one request and read its whole body (all of a stream), timing both."""
    headers = {DEADLINE_HEADER: str(deadline_s)} if deadline_s is not None else {}
    start = time.monotonic()
    async with client.stream("POST", URL, json=body, headers=headers) as response:
        content = await response.aread()
    return Outcome(response, content, time.monotonic() - start)


# --- one provider failing: the client never notices ---------------------------------------------


@pytest.mark.parametrize("body", [CHAT, STREAM], ids=["complete", "stream"])
async def test_primary_down_is_served_by_the_backup(
    client: httpx2.AsyncClient, primary: httpx2.Client, backup: httpx2.Client, body: dict[str, Any]
) -> None:
    scenario(primary, "primary_down")

    outcome = await call(client, body)

    assert outcome.status == 200
    assert outcome.served_by == "backup"
    assert outcome.header("x-fallback-used") == "true"
    assert outcome.attempts == 3  # the primary, its one retry, the backup
    assert outcome.elapsed_s < 1


async def test_a_long_retry_after_moves_on_at_once(
    client: httpx2.AsyncClient, primary: httpx2.Client, backup: httpx2.Client
) -> None:
    """429 with Retry-After: 2, longer than we wait for: the backup, without waiting."""
    scenario(primary, "rate_limited")

    outcome = await call(client, CHAT)

    assert (outcome.status, outcome.served_by, outcome.attempts) == (200, "backup", 2)
    assert outcome.elapsed_s < 1  # nowhere near the 2 s the primary asked for


async def test_a_short_retry_after_is_waited_for(
    client: httpx2.AsyncClient, primary: httpx2.Client, backup: httpx2.Client
) -> None:
    """429 with Retry-After: 1: worth waiting for, and by then the primary has recovered."""
    primary.put(
        "/_mock/faults",
        json={"error_rate": 1.0, "error_status": 429, "retry_after_s": 1, "recover_after_s": 0.5},
    ).raise_for_status()

    outcome = await call(client, CHAT)

    assert (outcome.status, outcome.served_by, outcome.attempts) == (200, "primary", 2)
    assert outcome.header("x-fallback-used") == "false"
    assert outcome.elapsed_s >= 0.95  # the wait was honoured (timer tick aside)


async def test_a_hanging_primary_times_out_and_falls_back(
    client: httpx2.AsyncClient, primary: httpx2.Client, backup: httpx2.Client
) -> None:
    scenario(primary, "hanging")

    outcome = await call(client, CHAT)

    assert (outcome.status, outcome.served_by, outcome.attempts) == (200, "backup", 3)
    # Two attempts at the primary, each ended by the total timeout, then the backup.
    assert 2 * TOTAL_S <= outcome.elapsed_s < 2 * TOTAL_S + SLACK_S


async def test_a_slow_first_token_times_out_and_falls_back(
    client: httpx2.AsyncClient, primary: httpx2.Client, backup: httpx2.Client
) -> None:
    """The primary's stream starts at once but its first chunk would take 5 s."""
    scenario(primary, "slow_first_token")

    outcome = await call(client, STREAM)

    assert (outcome.status, outcome.served_by, outcome.attempts) == (200, "backup", 3)
    assert outcome.events()[-1] == "[DONE]"
    assert 2 * TTFT_S <= outcome.elapsed_s < 2 * TTFT_S + SLACK_S


async def test_a_stream_cut_midway_is_reported_not_spliced(
    client: httpx2.AsyncClient, primary: httpx2.Client, backup: httpx2.Client
) -> None:
    scenario(primary, "stream_cut")

    outcome = await call(client, STREAM)

    assert (outcome.status, outcome.served_by) == (200, "primary")  # committed
    events = outcome.events()
    assert "[DONE]" not in events
    assert json.loads(events[-1])["error"]["code"] == "upstream_error"
    assert backup.get("/_mock/stats").json()["started"] == 0  # nothing spliced on


# --- everything failing: fast, honest answers ---------------------------------------------------


async def test_with_every_provider_down_the_gateway_answers_503_at_once(
    client: httpx2.AsyncClient, primary: httpx2.Client, backup: httpx2.Client
) -> None:
    scenario(primary, "primary_down")
    scenario(backup, "primary_down")

    # The first requests try both and report the upstream failure; meanwhile both
    # breakers see their failures and open.
    codes = []
    for _ in range(4):
        outcome = await call(client, CHAT)
        codes.append(outcome.error_code)
        if outcome.error_code == "all_providers_unavailable":
            break
    assert codes[0] == "upstream_error"
    assert codes[-1] == "all_providers_unavailable"

    # From now on, no provider is called and the answer is immediate.
    outcome = await call(client, CHAT)
    assert outcome.status == 503
    assert outcome.error_code == "all_providers_unavailable"
    assert outcome.attempts == 0
    assert 0 < int(outcome.header("retry-after") or 0) <= 30  # when a cooldown ends
    assert outcome.elapsed_s < 0.1


async def test_once_the_breaker_opens_a_hanging_primary_costs_nothing(
    client: httpx2.AsyncClient, primary: httpx2.Client, backup: httpx2.Client
) -> None:
    """Breaker and fallback together: once the primary's breaker is open, requests go
    straight to the backup, one attempt each, with no time spent on the primary."""
    scenario(primary, "hanging")
    for _ in range(2):  # two requests' worth of timeouts open the primary's breaker
        assert (await call(client, CHAT)).served_by == "backup"

    outcomes = await asyncio.gather(*(call(client, CHAT) for _ in range(5)))

    for outcome in outcomes:
        assert (outcome.status, outcome.served_by, outcome.attempts) == (200, "backup", 1)
        assert outcome.elapsed_s < TOTAL_S  # never waited on the hanging primary


# --- the deadline: never exceeded, whatever the providers do --------------------------------------

DEADLINE_S = 0.8
SLOW_SCENARIOS = [
    ("hanging", CHAT),
    ("hanging", STREAM),
    ("slow", CHAT),
    ("slow_first_token", STREAM),
    ("stalled_stream", STREAM),
]


@pytest.mark.parametrize(
    ("name", "body"),
    SLOW_SCENARIOS,
    ids=[
        f"{name}-{'stream' if body.get('stream') else 'complete'}" for name, body in SLOW_SCENARIOS
    ],
)
async def test_the_deadline_is_never_exceeded(
    client: httpx2.AsyncClient,
    primary: httpx2.Client,
    backup: httpx2.Client,
    name: str,
    body: dict[str, Any],
) -> None:
    """Both providers stuck, and a client that can wait 0.8 s: whatever the retries,
    timeouts and fallbacks would add up to, the answer comes within the deadline."""
    scenario(primary, name)
    scenario(backup, name)

    outcome = await call(client, body, deadline_s=DEADLINE_S)

    assert outcome.elapsed_s < DEADLINE_S + SLACK_S
    if outcome.status == 200:
        # A stream committed before the deadline: it ends with an in-stream error.
        assert body.get("stream")
        assert json.loads(outcome.events()[-1])["error"]["code"] == "upstream_timeout"
    else:
        assert (outcome.status, outcome.error_code) == (504, "upstream_timeout")
