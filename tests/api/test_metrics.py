"""``GET /metrics``: every metric there after the traffic that should move it, with labels
that stay bounded whatever clients send."""

import asyncio
from collections.abc import AsyncIterator
from dataclasses import replace
from typing import Any

import httpx2
import pytest
from fastapi import FastAPI
from prometheus_client.parser import text_string_to_metric_families
from pydantic import SecretStr

from gateway.api.dependencies import authenticate, get_providers, get_router
from gateway.auth.principal import Principal
from gateway.core.budgets import Budget, BudgetPeriod, BudgetScope
from gateway.core.errors import BudgetExceededError
from gateway.domain import ChatChunk, ChatRequest, ChatResult, ErrorCategory, ProviderError
from gateway.limits import LocalRateLimiter
from gateway.main import create_app
from gateway.providers import CallTimeouts
from gateway.resilience.breaker import BreakerRegistry
from gateway.routing import Router
from gateway.routing.config import BreakerConfig, parse_routing_config
from gateway.settings import (
    CacheSettings,
    RateLimitSettings,
    RedisSettings,
    Settings,
    UsageSettings,
)
from tests.conftest import TEST_PRINCIPAL, skip_auth
from tests.fakes import FakeProvider, MemoryResponseCache, closed_port

URL = "/v1/chat/completions"
CHAT: dict[str, Any] = {
    "model": "fast",
    "messages": [{"role": "user", "content": "hi"}],
}
STREAM = {**CHAT, "stream": True}
MODEL = {"m": {"capabilities": ["streaming"], "context_window": 16000}}
ROUTING = {
    "version": 1,
    "aliases": {
        "fast": {
            "candidates": [
                {"provider": "primary", "model": "m"},
                {"provider": "backup", "model": "m"},
            ]
        }
    },
    "models": {"primary": MODEL, "backup": MODEL},
    "cache": {"fast": {"enabled": True, "ttl_s": 60}},
    "retry": {"max_attempts": 3, "base_s": 0.001, "cap_s": 0.002},
}
DOWN = ProviderError(ErrorCategory.SERVER, "down", provider="primary", status=500)

# Every metric an alert or a dashboard may rely on.
NAMES = {
    "gateway_requests_total",
    "gateway_request_duration_seconds_count",
    "gateway_ttft_seconds_count",
    "gateway_upstream_attempts_total",
    "gateway_fallback_total",
    "gateway_retries_total",
    "gateway_circuit_state",
    "gateway_inflight_requests",
    "gateway_tokens_total",
    "gateway_cost_usd_total",
    "gateway_cache_requests_total",
    "gateway_ratelimit_rejections_total",
    "gateway_budget_rejections_total",
    "gateway_config_reloads_total",
}


@pytest.fixture
def settings() -> Settings:
    return Settings(_env_file=None, env="test", cache=CacheSettings(enabled=True))


@pytest.fixture
def primary() -> FakeProvider:
    return FakeProvider(name="primary")


@pytest.fixture
def backup() -> FakeProvider:
    return FakeProvider(name="backup")


@pytest.fixture
def app(settings: Settings, primary: FakeProvider, backup: FakeProvider) -> FastAPI:
    app = skip_auth(create_app(settings))
    router = Router(parse_routing_config(ROUTING))
    app.dependency_overrides[get_router] = lambda: router
    app.dependency_overrides[get_providers] = lambda: {"primary": primary, "backup": backup}
    return app


@pytest.fixture
async def client(app: FastAPI) -> AsyncIterator[httpx2.AsyncClient]:
    transport = httpx2.ASGITransport(app=app)
    async with (
        app.router.lifespan_context(app),
        httpx2.AsyncClient(transport=transport, base_url="http://testserver") as client,
    ):
        app.state.response_cache = MemoryResponseCache()
        yield client


class SlowProvider(FakeProvider):
    """Says when a call has reached it."""

    def __init__(self, delay_s: float) -> None:
        super().__init__(name="primary", delay_s=delay_s)
        self.started = asyncio.Event()

    async def complete(
        self, request: ChatRequest, *, model: str, timeouts: CallTimeouts | None = None
    ) -> ChatResult:
        self.started.set()
        return await super().complete(request, model=model, timeouts=timeouts)


class Scrape:
    """A parsed exposition: ``scrape("name", label="value")`` is that series' value."""

    def __init__(self, text: str) -> None:
        self.text = text
        families = text_string_to_metric_families(text)
        self.samples = [s for family in families for s in family.samples]

    def __call__(self, name: str, **labels: str) -> float | None:
        for sample in self.samples:
            if sample.name == name and sample.labels == labels:
                return float(sample.value)
        return None

    def names(self) -> set[str]:
        return {sample.name for sample in self.samples}


async def scrape(client: httpx2.AsyncClient) -> Scrape:
    response = await client.get("/metrics")
    assert response.status_code == 200
    return Scrape(response.text)


class FullLedger:
    """A budget ledger with nothing left for the tenant."""

    async def reserve(self, *_: object, **__: object) -> None:
        raise BudgetExceededError("spent", scope="tenant")


def price_the_providers(app: FastAPI) -> None:
    """Give the fake candidates the shipped price of a mock model."""
    manager = app.state.config_manager
    original = manager.current.prices.price_at

    class Prices:
        def price_at(self, _provider: str, _model: str, when: Any) -> Any:
            return original("mock", "mock-small", when)

    manager.current = replace(manager.current, prices=Prices())


async def test_every_metric_is_there_after_traffic(
    app: FastAPI, client: httpx2.AsyncClient, primary: FakeProvider
) -> None:
    price_the_providers(app)
    primary.error = DOWN
    await client.post(URL, json=CHAT)  # retried, then served by the backup
    await client.post(URL, json=STREAM)
    # Refused by each limit.
    app.state.rate_limiter = LocalRateLimiter()
    app.dependency_overrides[authenticate] = lambda: _caller(rpm_limit=1)
    await client.post(URL, json=CHAT)
    assert (await client.post(URL, json=CHAT)).status_code == 429
    app.state.rate_limiter = None
    app.state.budget_ledger = FullLedger()
    app.dependency_overrides[authenticate] = lambda: _caller(budget=True)
    assert (await client.post(URL, json=CHAT)).status_code == 429

    found = await scrape(client)

    assert found.names() >= NAMES


def _caller(*, rpm_limit: int | None = None, budget: bool = False) -> Principal:
    cap = Budget(
        scope=BudgetScope.TENANT,
        scope_id=TEST_PRINCIPAL.tenant_id,
        period=BudgetPeriod.DAILY,
        limit_usd=1,  # type: ignore[arg-type]
    )
    return Principal(
        tenant_id=TEST_PRINCIPAL.tenant_id,
        tenant_name=TEST_PRINCIPAL.tenant_name,
        key_id=TEST_PRINCIPAL.key_id,
        key_prefix=TEST_PRINCIPAL.key_prefix,
        scopes=TEST_PRINCIPAL.scopes,
        rpm_limit=rpm_limit,
        budgets=(cap,) if budget else (),
    )


async def test_a_served_request_is_counted_timed_and_costed(
    app: FastAPI, client: httpx2.AsyncClient
) -> None:
    price_the_providers(app)
    response = await client.post(URL, json=CHAT)

    found = await scrape(client)

    served = {"alias": "fast", "provider": "primary"}
    assert found("gateway_requests_total", status_class="2xx", cache="bypass", **served) == 1
    assert found("gateway_request_duration_seconds_count", alias="fast", stream="false") == 1
    assert found("gateway_tokens_total", direction="input", alias="fast") == 5
    assert found("gateway_tokens_total", direction="output", alias="fast") == 4
    cost = found("gateway_cost_usd_total", **served)
    assert cost == pytest.approx(float(response.headers["x-cost-usd"]))
    assert cost
    assert found("gateway_upstream_attempts_total", provider="primary", outcome="ok") == 1
    assert found("gateway_circuit_state", provider="primary", model="m") == 0
    assert found("gateway_inflight_requests", provider="primary") == 0
    assert "gateway_ttft_seconds_count" not in found.names()  # for streams only
    assert "_created" not in found.text


async def test_retries_and_fallbacks_say_from_where_and_why(
    client: httpx2.AsyncClient, primary: FakeProvider
) -> None:
    primary.error = DOWN

    assert (await client.post(URL, json=CHAT)).status_code == 200

    found = await scrape(client)
    assert found("gateway_upstream_attempts_total", provider="primary", outcome="server") == 2
    assert found("gateway_upstream_attempts_total", provider="backup", outcome="ok") == 1
    assert found("gateway_retries_total", provider="primary", reason="server_error") == 1
    hop = {"from_provider": "primary", "to_provider": "backup"}
    assert found("gateway_fallback_total", alias="fast", **hop) == 1


async def test_an_open_breaker_reads_2_and_its_skips_are_fallbacks_not_attempts(
    app: FastAPI, client: httpx2.AsyncClient, primary: FakeProvider
) -> None:
    registry: BreakerRegistry = app.state.config_manager.current.breakers
    registry._config = BreakerConfig(window=2, min_calls=2, failure_rate=0.5, cooldown_s=60)
    primary.error = DOWN
    await client.post(URL, json=CHAT)  # two failures open it

    await client.post(URL, json=CHAT)

    found = await scrape(client)
    assert found("gateway_circuit_state", provider="primary", model="m") == 2
    assert found("gateway_upstream_attempts_total", provider="primary", outcome="server") == 2
    hop = {"from_provider": "primary", "to_provider": "backup"}
    assert found("gateway_fallback_total", alias="fast", **hop) == 2


async def test_a_stream_has_a_time_to_first_token_and_a_cut_is_a_failed_attempt(
    client: httpx2.AsyncClient, primary: FakeProvider
) -> None:
    primary.chunks = (ChatChunk(content="Hel"), DOWN)

    assert (await client.post(URL, json=STREAM)).status_code == 200

    found = await scrape(client)
    assert found("gateway_ttft_seconds_count", alias="fast", provider="primary") == 1
    assert found("gateway_request_duration_seconds_count", alias="fast", stream="true") == 1
    assert found("gateway_upstream_attempts_total", provider="primary", outcome="server") == 1
    assert found("gateway_upstream_attempts_total", provider="primary", outcome="ok") is None


async def test_calls_in_flight_are_visible_while_they_run(
    app: FastAPI, client: httpx2.AsyncClient
) -> None:
    primary = SlowProvider(delay_s=0.5)
    app.dependency_overrides[get_providers] = lambda: {"primary": primary}
    request = asyncio.create_task(client.post(URL, json=CHAT))
    await primary.started.wait()

    during = await scrape(client)
    await request

    assert during("gateway_inflight_requests", provider="primary") == 1
    assert (await scrape(client))("gateway_inflight_requests", provider="primary") == 0


async def test_a_call_the_caller_abandoned_is_aborted(
    app: FastAPI, client: httpx2.AsyncClient
) -> None:
    primary = SlowProvider(delay_s=30)
    app.dependency_overrides[get_providers] = lambda: {"primary": primary}
    request = asyncio.create_task(client.post(URL, json=CHAT))
    await primary.started.wait()
    request.cancel()
    await asyncio.wait([request])

    found = await scrape(client)
    assert found("gateway_upstream_attempts_total", provider="primary", outcome="aborted") == 1
    assert found("gateway_inflight_requests", provider="primary") == 0


async def test_cache_results_are_counted_and_a_hit_has_no_provider(
    client: httpx2.AsyncClient,
) -> None:
    for _ in range(3):
        await client.post(URL, json=CHAT | {"temperature": 0})
    await client.post(URL, json=CHAT | {"temperature": 1})

    found = await scrape(client)
    results = {r: found("gateway_cache_requests_total", result=r) for r in ("miss", "hit")}
    assert results == {"miss": 1, "hit": 2}
    assert found("gateway_cache_requests_total", result="bypass") == 1
    hit = {"provider": "none", "cache": "hit"}
    assert found("gateway_requests_total", alias="fast", status_class="2xx", **hit) == 2


async def test_rate_limit_rejections_say_which_limit(
    app: FastAPI, client: httpx2.AsyncClient
) -> None:
    limits = RateLimitSettings(enabled=True, default_tpm=100)
    app.state.settings = app.state.settings.model_copy(update={"rate_limit": limits})
    app.state.rate_limiter = LocalRateLimiter()
    app.dependency_overrides[authenticate] = lambda: _caller(rpm_limit=2)

    sizes = (10, 99, 10)  # fits; more tokens than are left; a third request of two
    statuses = [(await client.post(URL, json=CHAT | {"max_tokens": n})).status_code for n in sizes]

    found = await scrape(client)
    assert statuses == [200, 429, 429]
    assert found("gateway_ratelimit_rejections_total", reason="tokens") == 1
    assert found("gateway_ratelimit_rejections_total", reason="requests") == 1


async def test_a_budget_rejection_says_whose_budget(
    app: FastAPI, client: httpx2.AsyncClient
) -> None:
    price_the_providers(app)
    app.state.budget_ledger = FullLedger()
    app.dependency_overrides[authenticate] = lambda: _caller(budget=True)

    assert (await client.post(URL, json=CHAT)).status_code == 429

    assert (await scrape(client))("gateway_budget_rejections_total", scope="tenant") == 1


async def test_what_clients_send_never_becomes_a_label(client: httpx2.AsyncClient) -> None:
    for i in range(5):
        response = await client.post(URL, json=CHAT | {"model": f"made-up-{i}"})
        assert response.status_code == 404
        await client.post(f"/v1/nowhere-{i}", json={})
    await client.post(URL, content=b"not json")
    await client.post(URL, json=CHAT)

    found = await scrape(client)

    unknown = {"alias": "none", "provider": "none", "cache": "none"}
    assert found("gateway_requests_total", status_class="4xx", **unknown) == 6
    values = {value for sample in found.samples for value in sample.labels.values()}
    assert not any("made-up" in value or "nowhere" in value for value in values)
    assert not values & {TEST_PRINCIPAL.key_prefix, str(TEST_PRINCIPAL.tenant_id)}
    labels = {label for sample in found.samples for label in sample.labels}
    assert not labels & {"key", "key_id", "key_prefix", "tenant", "tenant_id", "request_id"}


async def test_a_request_shed_under_load_is_counted(
    app: FastAPI, client: httpx2.AsyncClient
) -> None:
    limiter = app.state.admission
    while limiter.in_flight < limiter.max_in_flight:
        await limiter.try_acquire()

    assert (await client.post(URL, json=CHAT)).status_code == 503

    found = await scrape(client)  # itself not shed
    unknown = {"alias": "none", "provider": "none", "cache": "none"}
    assert found("gateway_requests_total", status_class="5xx", **unknown) == 1


async def test_metrics_need_no_key_and_have_the_prometheus_content_type(
    settings: Settings,
) -> None:
    app = create_app(settings)  # authentication on
    transport = httpx2.ASGITransport(app=app)
    async with (
        app.router.lifespan_context(app),
        httpx2.AsyncClient(transport=transport, base_url="http://testserver") as client,
    ):
        response = await client.get("/metrics")

    assert response.status_code == 200
    content_type = response.headers["content-type"]
    assert content_type.startswith("text/plain; version=")
    assert content_type.count("charset") == 1


async def test_two_apps_do_not_share_counts(
    app: FastAPI, client: httpx2.AsyncClient, settings: Settings
) -> None:
    await client.post(URL, json=CHAT)

    other = create_app(settings).state.metrics.render(usage_lag_s=None).decode()

    assert "gateway_requests_total{" not in other


async def test_with_redis_down_everything_but_the_lag_is_reported() -> None:
    dead = RedisSettings(dsn=SecretStr(f"redis://127.0.0.1:{closed_port()}/0"))
    app = create_app(
        Settings(_env_file=None, env="test", redis=dead, usage=UsageSettings(enabled=True))
    )
    transport = httpx2.ASGITransport(app=app)
    async with (
        app.router.lifespan_context(app),
        httpx2.AsyncClient(transport=transport, base_url="http://testserver") as client,
    ):
        found = await scrape(client)

    assert "gateway_usage_pipeline_lag_seconds" not in found.names()
    assert found("gateway_usage_events_total", outcome="failed") == 0


def test_a_known_lag_is_reported(settings: Settings) -> None:
    text = create_app(settings).state.metrics.render(usage_lag_s=12.5).decode()

    assert Scrape(text)("gateway_usage_pipeline_lag_seconds") == 12.5
