import dataclasses
import random
from collections.abc import AsyncIterator
from typing import Any

import httpx2
import pytest
from fastapi import FastAPI

from mock_provider.app import create_app
from mock_provider.faults import FailureMode, FaultConfig
from mock_provider.scenarios import (
    HEALTHY,
    SCENARIOS,
    Scenario,
    UnknownScenarioError,
    get_scenario,
)
from mock_provider.sse import InjectedStreamCut

BODY = {"model": "mock-small", "messages": [{"role": "user", "content": "hi"}]}


class RecordingSleep:
    def __init__(self) -> None:
        self.delays: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.delays.append(seconds)


@pytest.fixture
def sleeper() -> RecordingSleep:
    return RecordingSleep()


@pytest.fixture
def mock_app(sleeper: RecordingSleep) -> FastAPI:
    return create_app(rng=random.Random(7), sleep=sleeper)


@pytest.fixture
async def mock_client(mock_app: FastAPI) -> AsyncIterator[httpx2.AsyncClient]:
    transport = httpx2.ASGITransport(app=mock_app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://mock") as client:
        yield client


async def switch(client: httpx2.AsyncClient, name: str) -> dict[str, Any]:
    response = await client.post("/_mock/scenario", json={"name": name})
    assert response.status_code == 200, response.text
    result: dict[str, Any] = response.json()
    return result


async def chat(client: httpx2.AsyncClient, **body: Any) -> httpx2.Response:
    return await client.post("/v1/chat/completions", json={**BODY, **body})


# --- switching scenarios changes behaviour ------------------------------------------


async def test_primary_down(mock_client: httpx2.AsyncClient) -> None:
    await switch(mock_client, "primary_down")

    statuses = {(await chat(mock_client)).status_code for _ in range(20)}

    assert statuses == {503}


async def test_flaky_30pct(mock_client: httpx2.AsyncClient) -> None:
    await switch(mock_client, "flaky_30pct")

    statuses = [(await chat(mock_client)).status_code for _ in range(300)]

    assert set(statuses) == {200, 503}
    assert 0.22 < statuses.count(503) / 300 < 0.38


async def test_rate_limited(mock_client: httpx2.AsyncClient) -> None:
    await switch(mock_client, "rate_limited")

    response = await chat(mock_client)

    assert response.status_code == 429
    assert response.headers["retry-after"] == "2"


async def test_slow(mock_client: httpx2.AsyncClient, sleeper: RecordingSleep) -> None:
    await switch(mock_client, "slow")

    response = await chat(mock_client)

    assert response.status_code == 200
    [delay] = sleeper.delays
    assert 2.0 <= delay <= 2.5


async def test_garbage_responses(mock_client: httpx2.AsyncClient) -> None:
    await switch(mock_client, "garbage_responses")

    response = await chat(mock_client)

    assert response.status_code == 200
    assert response.headers["x-mock-fault"] == "malformed"


async def test_stream_cut(mock_client: httpx2.AsyncClient) -> None:
    await switch(mock_client, "stream_cut")

    assert (await chat(mock_client)).status_code == 200  # plain requests are unaffected
    with pytest.raises(InjectedStreamCut):
        await chat(mock_client, stream=True)


async def test_switching_replaces_the_previous_scenario(mock_client: httpx2.AsyncClient) -> None:
    await switch(mock_client, "primary_down")
    await switch(mock_client, "rate_limited")

    assert (await chat(mock_client)).status_code == 429


async def test_reset_returns_to_healthy(mock_client: httpx2.AsyncClient) -> None:
    await switch(mock_client, "primary_down")

    reset = await mock_client.delete("/_mock/scenario")

    assert reset.json() == {"name": HEALTHY, "faults": FaultConfig().model_dump()}
    assert (await chat(mock_client)).status_code == 200


async def test_headers_still_override_a_scenario(mock_client: httpx2.AsyncClient) -> None:
    await switch(mock_client, "primary_down")

    assert (await chat(mock_client, stream=False)).status_code == 503
    response = await mock_client.post(
        "/v1/chat/completions", json=BODY, headers={"X-Mock-Error-Rate": "0"}
    )
    assert response.status_code == 200


# --- the active scenario and the catalogue ------------------------------------------


async def test_active_scenario_is_reported(mock_client: httpx2.AsyncClient) -> None:
    assert (await mock_client.get("/_mock/scenario")).json()["name"] == HEALTHY

    result = await switch(mock_client, "brownout")

    assert result == {"name": "brownout", "faults": SCENARIOS["brownout"].faults.model_dump()}
    assert (await mock_client.get("/_mock/scenario")).json() == result


async def test_setting_faults_by_hand_is_a_custom_scenario(
    mock_client: httpx2.AsyncClient,
) -> None:
    await switch(mock_client, "primary_down")
    await mock_client.put("/_mock/faults", json={"latency_ms": 5})

    assert (await mock_client.get("/_mock/scenario")).json()["name"] == "custom"

    await mock_client.delete("/_mock/faults")
    assert (await mock_client.get("/_mock/scenario")).json()["name"] == HEALTHY


async def test_unknown_scenario_is_a_404_listing_the_known_ones(
    mock_client: httpx2.AsyncClient,
) -> None:
    response = await mock_client.post("/_mock/scenario", json={"name": "mostly_fine"})

    assert response.status_code == 404
    message = response.json()["error"]["message"]
    assert "mostly_fine" in message
    assert "primary_down" in message
    assert (await mock_client.get("/_mock/scenario")).json()["name"] == HEALTHY


async def test_list_scenarios(mock_client: httpx2.AsyncClient) -> None:
    listed = (await mock_client.get("/_mock/scenarios")).json()

    assert [s["name"] for s in listed] == list(SCENARIOS)
    assert all(s["description"] for s in listed)


# --- starting in a scenario ----------------------------------------------------------


async def test_app_can_start_in_a_scenario() -> None:
    app = create_app(scenario="primary_down")
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://mock") as client:
        assert (await chat(client)).status_code == 503


def test_unknown_start_scenario_fails_at_startup() -> None:
    with pytest.raises(UnknownScenarioError, match="nope"):
        create_app(scenario="nope")


# --- the registry itself ---------------------------------------------------------------


def test_the_plan_s_scenarios_exist() -> None:
    assert {"healthy", "primary_down", "flaky_30pct"} <= set(SCENARIOS)


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_every_scenario_is_consistent(name: str) -> None:
    scenario = SCENARIOS[name]

    assert scenario.name == name
    assert scenario.description.endswith(".")
    assert FaultConfig.model_validate(scenario.faults.model_dump()) == scenario.faults


def test_registry_is_read_only() -> None:
    with pytest.raises(TypeError):
        SCENARIOS["new"] = SCENARIOS[HEALTHY]  # type: ignore[index]


def test_scenarios_are_frozen_and_slotted() -> None:
    scenario = get_scenario("primary_down")

    with pytest.raises(dataclasses.FrozenInstanceError):
        scenario.name = "other"  # type: ignore[misc]
    assert not hasattr(scenario, "__dict__")
    assert Scenario.__slots__ == ("name", "description", "faults")


def test_scenario_faults_are_frozen_too() -> None:
    with pytest.raises(ValueError, match="frozen"):
        get_scenario("primary_down").faults.error_rate = 0  # type: ignore[misc]


def test_hanging_and_resets_use_their_failure_modes() -> None:
    assert get_scenario("hanging").faults.failure is FailureMode.HANG
    assert get_scenario("connection_resets").faults.failure is FailureMode.RESET


def test_unknown_scenario_error_message() -> None:
    error = UnknownScenarioError("x")

    assert isinstance(error, KeyError)
    assert str(error).startswith("Unknown scenario 'x'. Known: healthy, primary_down")
