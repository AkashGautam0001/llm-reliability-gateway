"""``POST /v1/admin/config/reload`` on the real app, in front of a real mock provider.

Each test edits config files of its own and reloads them, as an operator would.
"""

import asyncio
import json
from collections import Counter
from pathlib import Path
from typing import Any

import httpx2
import pytest
from fastapi import FastAPI
from pydantic import AnyHttpUrl, SecretStr

from gateway.api.dependencies import authenticate
from gateway.auth.principal import ALL_ALIASES, Principal, Scopes
from gateway.live_config import ConfigManager, LiveConfig
from gateway.main import create_app
from gateway.providers import PROVIDER_NAMES
from gateway.settings import AnthropicSettings, MockProviderSettings, OpenAISettings, Settings
from tests.conftest import TEST_PRINCIPAL

CHAT_URL = "/v1/chat/completions"
RELOAD_URL = "/v1/admin/config/reload"
CHAT: dict[str, Any] = {"model": "fast", "messages": [{"role": "user", "content": "Tell me"}]}


class Files:
    """The two config files, written as JSON (which is YAML too)."""

    def __init__(self, directory: Path) -> None:
        self.routing = directory / "routing.yaml"
        self.pricing = directory / "pricing.yaml"
        self.route(1)
        self.price(1)

    def route(self, version: int, model: str = "mock-small", **sections: Any) -> None:
        spec = {"capabilities": ["streaming"], "context_window": 16000}
        config = {
            "version": version,
            "aliases": {"fast": {"candidates": [{"provider": "mock", "model": model}]}},
            "models": {"mock": {model: spec}},
            **sections,
        }
        self.routing.write_text(json.dumps(config), encoding="utf-8")

    def price(self, version: int, usd: int = 1) -> None:
        entry = {"effective_from": "2026-01-01T00:00:00Z", "input_per_mtok": usd}
        entry["output_per_mtok"] = usd
        prices = {"mock": {"mock-small": [entry], "mock-large": [entry]}}
        self.pricing.write_text(
            json.dumps({"version": version, "prices": prices}), encoding="utf-8"
        )


@pytest.fixture
def files(tmp_path: Path) -> Files:
    return Files(tmp_path)


@pytest.fixture
def settings(live_url: str, files: Files) -> Settings:
    return Settings(
        _env_file=None,
        env="test",
        mock=MockProviderSettings(base_url=AnyHttpUrl(f"{live_url}/v1")),
        routing_config=files.routing,
        pricing_config=files.pricing,
    )


@pytest.fixture
def app(settings: Settings) -> FastAPI:
    app = create_app(settings)
    admin = Principal(
        tenant_id=TEST_PRINCIPAL.tenant_id,
        tenant_name="test-tenant",
        key_id=TEST_PRINCIPAL.key_id,
        key_prefix="adminadminad",
        scopes=Scopes(aliases=frozenset({ALL_ALIASES}), admin=True),
    )
    app.dependency_overrides[authenticate] = lambda: admin
    return app


def current(app: FastAPI) -> LiveConfig:
    manager: ConfigManager = app.state.config_manager
    return manager.current


async def test_a_reload_switches_routes_and_prices(
    client: httpx2.AsyncClient, files: Files, caplog: pytest.LogCaptureFixture
) -> None:
    before = await client.post(CHAT_URL, json=CHAT)
    files.route(2, "mock-large")
    files.price(5, usd=2)

    response = await client.post(RELOAD_URL)
    after = await client.post(CHAT_URL, json=CHAT)

    assert response.status_code == 200
    assert response.json() == {
        "routing": {"version": 2, "previous": 1},
        "pricing": {"version": 5, "previous": 1},
    }
    assert before.headers["x-gateway-model"] == "mock-small"
    assert after.headers["x-gateway-model"] == "mock-large"
    cost = [float(r.headers["x-cost-usd"]) for r in (before, after)]
    tokens = [r.json()["usage"]["total_tokens"] for r in (before, after)]
    assert cost[0] / tokens[0] * 2 == pytest.approx(cost[1] / tokens[1])
    records: list[Any] = [r.msg for r in caplog.records if r.name == "gateway.config"]
    [logged] = [r for r in records if r["event"] == "config_reloaded"]
    assert (logged["routing_version"], logged["previous_routing_version"]) == (2, 1)
    assert logged["key_prefix"] == "adminadminad"


async def test_a_bad_config_is_rejected_and_the_old_one_kept(
    app: FastAPI, client: httpx2.AsyncClient, files: Files
) -> None:
    kept = current(app)
    files.price(2, usd=2)  # valid, but must not be applied without the other
    files.route(2, retry={"max_attempts": 0})

    response = await client.post(RELOAD_URL)

    assert response.status_code == 422
    error = response.json()["error"]
    assert (error["code"], error["retryable"]) == ("invalid_config", False)
    assert "retry.max_attempts" in error["message"]
    assert current(app) is kept
    assert (await client.post(CHAT_URL, json=CHAT)).status_code == 200
    metrics = (await client.get("/metrics")).text
    assert 'gateway_config_reloads_total{outcome="rejected"} 1.0' in metrics
    assert 'gateway_config_reloads_total{outcome="ok"} 0.0' in metrics


@pytest.mark.parametrize("name", ["routing", "pricing"])
async def test_a_change_without_a_new_version_is_rejected(
    app: FastAPI, client: httpx2.AsyncClient, files: Files, name: str
) -> None:
    kept = current(app)
    if name == "routing":
        files.route(1, "mock-large")
    else:
        files.price(1, usd=2)

    response = await client.post(RELOAD_URL)

    assert response.status_code == 422
    assert "its version is still 1" in response.json()["error"]["message"]
    assert current(app) is kept


async def test_an_earlier_version_can_be_restored(
    app: FastAPI, client: httpx2.AsyncClient, files: Files
) -> None:
    files.route(2, "mock-large")
    await client.post(RELOAD_URL)
    files.route(1)

    response = await client.post(RELOAD_URL)

    assert response.json()["routing"] == {"version": 1, "previous": 2}


async def test_state_survives_unless_its_section_changed(
    app: FastAPI, client: httpx2.AsyncClient, files: Files
) -> None:
    first = current(app)
    await client.post(RELOAD_URL)  # nothing changed
    assert current(app).router is first.router  # so `created` in /v1/models is stable

    files.route(2, "mock-large")
    await client.post(RELOAD_URL)
    second = current(app)
    assert second.router is not first.router
    assert second.breakers is first.breakers
    assert second.retry_budgets is first.retry_budgets
    assert second.bulkheads is first.bulkheads

    files.route(3, breaker={"window": 5, "min_calls": 5}, bulkhead={"max_concurrent": 7})
    await client.post(RELOAD_URL)
    third = current(app)
    assert third.breakers is not first.breakers
    assert third.retry_budgets is first.retry_budgets
    assert third.bulkheads.get("mock").limit == 7


async def test_only_admin_keys_may_reload(app: FastAPI, client: httpx2.AsyncClient) -> None:
    app.dependency_overrides[authenticate] = lambda: TEST_PRINCIPAL

    response = await client.post(RELOAD_URL)

    assert response.status_code == 403
    assert response.json()["error"]["code"] == "permission_denied"


async def test_reloading_under_load_drops_no_requests(
    client: httpx2.AsyncClient, files: Files, live_url: str
) -> None:
    """Twenty clients keep calling, plain and streamed, while the config is swapped back
    and forth and bad ones are refused. Every request is answered in full."""
    stop = asyncio.Event()
    served: Counter[str] = Counter()

    async def caller(stream: bool) -> None:
        while not stop.is_set():
            response = await client.post(CHAT_URL, json={**CHAT, "stream": stream})
            assert response.status_code == 200, response.text
            if stream:
                assert response.text.rstrip().endswith("data: [DONE]")
            served[response.headers["x-gateway-model"]] += 1

    async with httpx2.AsyncClient(base_url=live_url) as mock:
        # Slow enough that every reload happens with requests in flight.
        await mock.put("/_mock/faults", json={"latency_ms": 30, "chunk_delay_ms": 5})
        try:
            async with asyncio.TaskGroup() as group:
                for number in range(20):
                    group.create_task(caller(stream=number % 2 == 0))
                for version in range(2, 22):
                    files.route(version, "mock-large" if version % 2 == 0 else "mock-small")
                    assert (await client.post(RELOAD_URL)).status_code == 200
                    files.routing.write_text("version: [", encoding="utf-8")
                    assert (await client.post(RELOAD_URL)).status_code == 422
                    await asyncio.sleep(0.05)
                stop.set()
        finally:
            await mock.delete("/_mock/faults")

    assert min(served["mock-small"], served["mock-large"]) > 20
    assert set(served) == {"mock-small", "mock-large"}


async def test_every_provider_name_has_an_adapter(files: Files) -> None:
    """``gateway config validate`` accepts exactly the names a fully keyed gateway does."""
    app = create_app(
        Settings(
            _env_file=None,
            env="test",
            openai=OpenAISettings(api_key=SecretStr("k")),
            anthropic=AnthropicSettings(api_key=SecretStr("k")),
            routing_config=files.routing,
            pricing_config=files.pricing,
        )
    )

    async with app.router.lifespan_context(app):
        assert set(app.state.providers) == PROVIDER_NAMES
