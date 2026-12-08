import asyncio
import random
import time
from collections.abc import AsyncIterator
from typing import Any

import httpx2
import pytest
from fastapi import FastAPI

from mock_provider.app import create_app
from mock_provider.faults import (
    FaultConfig,
    FaultKind,
    FaultPlan,
    InvalidFaultHeaderError,
    config_for_request,
    openai_error_body,
    plan_faults,
)

# asyncio fires a timer once "now + clock resolution" passes its deadline, so a sleep can
# end up to one clock tick early: 15.6 ms on Windows. Lower bounds on real elapsed time
# allow for that; upper bounds stay strict.
TIMER_SLACK = 0.02

BODY = {"model": "mock-small", "messages": [{"role": "user", "content": "hi"}]}


class RecordingSleep:
    """Stands in for asyncio.sleep: remembers each delay instead of waiting."""

    def __init__(self) -> None:
        self.delays: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.delays.append(seconds)


@pytest.fixture
def sleeper() -> RecordingSleep:
    return RecordingSleep()


@pytest.fixture
def mock_app(sleeper: RecordingSleep) -> FastAPI:
    return create_app(rng=random.Random(42), sleep=sleeper)


@pytest.fixture
async def mock_client(mock_app: FastAPI) -> AsyncIterator[httpx2.AsyncClient]:
    transport = httpx2.ASGITransport(app=mock_app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://mock") as client:
        yield client


async def chat(client: httpx2.AsyncClient, **headers: str) -> httpx2.Response:
    return await client.post("/v1/chat/completions", json=BODY, headers=headers)


# --- the "done when" ---------------------------------------------------------------


async def test_status_header_forces_that_status(mock_client: httpx2.AsyncClient) -> None:
    response = await chat(mock_client, **{"X-Mock-Status": "503"})

    assert response.status_code == 503
    assert response.json()["error"]["type"] == "server_error"
    assert response.headers["x-mock-fault"] == "error"


async def test_error_rate_header_fails_about_that_share(mock_client: httpx2.AsyncClient) -> None:
    calls = 400
    statuses = [
        (await chat(mock_client, **{"X-Mock-Error-Rate": "0.5"})).status_code for _ in range(calls)
    ]

    failures = statuses.count(500)
    assert failures + statuses.count(200) == calls
    assert 0.4 < failures / calls < 0.6


# --- headers, defaults and the admin endpoint ---------------------------------------


async def test_no_faults_by_default(
    mock_client: httpx2.AsyncClient, sleeper: RecordingSleep
) -> None:
    response = await chat(mock_client)

    assert response.status_code == 200
    assert "x-mock-fault" not in response.headers
    assert sleeper.delays == []


async def test_latency_header_delays_the_response(
    mock_client: httpx2.AsyncClient, sleeper: RecordingSleep
) -> None:
    response = await chat(mock_client, **{"X-Mock-Latency-Ms": "250"})

    assert response.status_code == 200
    assert response.headers["x-mock-fault"] == "latency"
    assert sleeper.delays == [0.25]


async def test_jitter_adds_a_random_extra_delay(
    mock_client: httpx2.AsyncClient, sleeper: RecordingSleep
) -> None:
    for _ in range(50):
        await chat(mock_client, **{"X-Mock-Latency-Ms": "100", "X-Mock-Jitter-Ms": "50"})

    assert all(0.1 <= delay <= 0.15 for delay in sleeper.delays)
    assert len(set(sleeper.delays)) > 1


async def test_errors_are_delayed_too(
    mock_client: httpx2.AsyncClient, sleeper: RecordingSleep
) -> None:
    response = await chat(mock_client, **{"X-Mock-Latency-Ms": "100", "X-Mock-Status": "502"})

    assert response.status_code == 502
    assert response.headers["x-mock-fault"] == "latency,error"
    assert sleeper.delays == [0.1]


async def test_defaults_apply_to_every_request(mock_client: httpx2.AsyncClient) -> None:
    set_response = await mock_client.put(
        "/_mock/faults", json={"error_rate": 1.0, "error_status": 503}
    )
    assert set_response.status_code == 200

    assert (await chat(mock_client)).status_code == 503
    stored = (await mock_client.get("/_mock/faults")).json()
    assert (stored["error_rate"], stored["error_status"]) == (1.0, 503)


async def test_header_overrides_the_default(mock_client: httpx2.AsyncClient) -> None:
    await mock_client.put("/_mock/faults", json={"error_rate": 1.0})

    assert (await chat(mock_client, **{"X-Mock-Error-Rate": "0"})).status_code == 200


async def test_reset_clears_the_defaults(mock_client: httpx2.AsyncClient) -> None:
    await mock_client.put("/_mock/faults", json={"error_rate": 1.0})

    reset = await mock_client.delete("/_mock/faults")

    assert reset.json() == FaultConfig().model_dump()
    assert (await chat(mock_client)).status_code == 200


async def test_invalid_defaults_are_rejected(mock_client: httpx2.AsyncClient) -> None:
    response = await mock_client.put("/_mock/faults", json={"error_rate": 2})

    assert response.status_code == 400
    assert (await mock_client.get("/_mock/faults")).json() == FaultConfig().model_dump()


@pytest.mark.parametrize(
    ("header", "value"),
    [
        ("X-Mock-Status", "200"),
        ("X-Mock-Status", "abc"),
        ("X-Mock-Error-Rate", "1.5"),
        ("X-Mock-Latency-Ms", "-1"),
    ],
)
async def test_invalid_fault_header_is_a_400_naming_it(
    mock_client: httpx2.AsyncClient, header: str, value: str
) -> None:
    response = await chat(mock_client, **{header: value})

    assert response.status_code == 400
    assert header.lower() in response.json()["error"]["message"]


async def test_faults_apply_before_a_stream_starts(mock_client: httpx2.AsyncClient) -> None:
    response = await mock_client.post(
        "/v1/chat/completions", json={**BODY, "stream": True}, headers={"X-Mock-Status": "503"}
    )

    assert response.status_code == 503
    assert response.headers["content-type"] == "application/json"


async def test_latency_on_a_stream_is_reported(mock_client: httpx2.AsyncClient) -> None:
    response = await mock_client.post(
        "/v1/chat/completions", json={**BODY, "stream": True}, headers={"X-Mock-Latency-Ms": "5"}
    )

    assert response.status_code == 200
    assert response.headers["x-mock-fault"] == "latency"
    assert response.text.endswith("data: [DONE]\n\n")


async def test_slow_requests_do_not_block_each_other() -> None:
    """With asyncio.sleep, two 200 ms requests overlap. time.sleep would serialise them."""
    app = create_app()
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://mock") as client:
        start = time.perf_counter()
        responses = await asyncio.gather(
            chat(client, **{"X-Mock-Latency-Ms": "200"}),
            chat(client, **{"X-Mock-Latency-Ms": "200"}),
        )
        elapsed = time.perf_counter() - start

    assert [r.status_code for r in responses] == [200, 200]
    assert 0.2 - TIMER_SLACK <= elapsed < 0.39  # one after the other: >= 0.4 s


# --- the pure functions -------------------------------------------------------------


def test_no_headers_returns_the_defaults_unchanged() -> None:
    defaults = FaultConfig(latency_ms=10)

    assert config_for_request(defaults, {}) is defaults


def test_status_alone_means_always_fail() -> None:
    config = config_for_request(FaultConfig(), {"x-mock-status": "429"})

    assert (config.error_rate, config.error_status) == (1.0, 429)


def test_status_with_a_rate_keeps_the_rate() -> None:
    config = config_for_request(
        FaultConfig(), {"x-mock-status": "503", "x-mock-error-rate": "0.25"}
    )

    assert (config.error_rate, config.error_status) == (0.25, 503)


def test_invalid_header_error_names_the_header() -> None:
    with pytest.raises(InvalidFaultHeaderError, match="x-mock-error-rate"):
        config_for_request(FaultConfig(), {"x-mock-error-rate": "lots"})


def test_quiet_config_plans_nothing() -> None:
    assert plan_faults(FaultConfig(), random.Random(0)) == FaultPlan()


@pytest.mark.parametrize(("rate", "expected"), [(0.0, 0), (1.0, 1000)])
def test_error_rate_edges(rate: float, expected: int) -> None:
    rng = random.Random(0)
    config = FaultConfig(error_rate=rate)

    fired = sum(plan_faults(config, rng).failure is not None for _ in range(1000))

    assert fired == expected


def test_same_seed_same_faults() -> None:
    config = FaultConfig(error_rate=0.3, jitter_ms=100)

    def run(seed: int) -> list[FaultPlan]:
        rng = random.Random(seed)
        return [plan_faults(config, rng) for _ in range(20)]

    assert run(7) == run(7)
    assert run(7) != run(8)


def test_fault_kinds_are_strings() -> None:
    assert FaultKind.LATENCY == "latency"
    assert ",".join([FaultKind.LATENCY, FaultKind.ERROR]) == "latency,error"


@pytest.mark.parametrize(
    ("status", "error_type"),
    [
        (400, "invalid_request_error"),
        (401, "authentication_error"),
        (403, "permission_error"),
        (404, "invalid_request_error"),
        (429, "rate_limit_error"),
        (500, "server_error"),
        (503, "server_error"),
    ],
)
def test_error_body_types(status: int, error_type: str) -> None:
    body: dict[str, Any] = openai_error_body(status, "x")

    assert body["error"]["type"] == error_type
    assert body["error"]["message"] == "x"
