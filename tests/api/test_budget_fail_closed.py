"""Budgets on the chat endpoint when they can't be enforced: Redis down, or no price.

Budgets fail closed: a key with a budget is refused rather than served unchecked. A key
without one is served as before. (Enforcement itself is in tests/redis/test_budgets.py.)
"""

import asyncio
import uuid
from collections.abc import AsyncIterator, Iterator
from datetime import UTC, datetime
from decimal import Decimal

import httpx2
import pytest
from fastapi import FastAPI
from pydantic import SecretStr

from gateway.api.dependencies import authenticate, get_prices, get_providers
from gateway.auth.principal import ALL_ALIASES, Principal, Scopes
from gateway.core.budgets import Budget, BudgetPeriod, BudgetScope
from gateway.cost import Price, PriceTable
from gateway.main import create_app
from gateway.settings import BudgetSettings, RedisSettings, Settings
from tests.fakes import FakeProvider, closed_port

URL = "/v1/chat/completions"
CHAT = {"model": "fast", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 10}
PRICES = PriceTable(
    [
        Price(
            provider="mock",
            model="mock-small",
            effective_from=datetime(2026, 1, 1, tzinfo=UTC),
            input_per_mtok=Decimal(1),
            output_per_mtok=Decimal(2),
            cached_input_per_mtok=Decimal(1),
        )
    ]
)
KEY_ID = uuid.UUID(int=2)
DAILY = Budget(
    scope=BudgetScope.KEY, scope_id=KEY_ID, period=BudgetPeriod.DAILY, limit_usd=Decimal(10)
)


def principal(*budgets: Budget) -> Principal:
    return Principal(
        tenant_id=uuid.UUID(int=1),
        tenant_name="acme",
        key_id=KEY_ID,
        key_prefix="000000000000",
        scopes=Scopes(aliases=frozenset({ALL_ALIASES})),
        budgets=budgets,
    )


@pytest.fixture
def settings() -> Settings:
    # A Redis nothing listens on: every command is refused at once.
    dead = RedisSettings(dsn=SecretStr(f"redis://127.0.0.1:{closed_port()}/0"))
    return Settings(_env_file=None, env="test", redis=dead)


@pytest.fixture
def provider() -> FakeProvider:
    return FakeProvider(name="mock")


@pytest.fixture
def app(settings: Settings, provider: FakeProvider) -> Iterator[FastAPI]:
    app = create_app(settings)
    app.dependency_overrides[authenticate] = lambda: principal(DAILY)
    app.dependency_overrides[get_providers] = lambda: {"mock": provider}
    app.dependency_overrides[get_prices] = lambda: PRICES
    yield app
    app.dependency_overrides.clear()


@pytest.fixture
async def client(app: FastAPI) -> AsyncIterator[httpx2.AsyncClient]:
    transport = httpx2.ASGITransport(app=app)
    async with (
        app.router.lifespan_context(app),
        httpx2.AsyncClient(transport=transport, base_url="http://testserver") as client,
    ):
        yield client


@pytest.mark.parametrize("stream", [False, True])
async def test_a_key_with_a_budget_is_refused_while_redis_is_down(
    client: httpx2.AsyncClient, provider: FakeProvider, stream: bool
) -> None:
    response = await client.post(URL, json={**CHAT, "stream": stream})

    assert response.status_code == 503
    error = response.json()["error"]
    assert error["code"] == "budget_unavailable"
    assert error["retryable"] is True
    assert provider.calls == []


async def test_a_key_without_a_budget_is_served_while_redis_is_down(
    app: FastAPI, client: httpx2.AsyncClient
) -> None:
    app.dependency_overrides[authenticate] = lambda: principal()

    response = await client.post(URL, json=CHAT)

    assert response.status_code == 200


async def test_a_budget_cannot_cap_a_model_without_a_price(
    app: FastAPI, client: httpx2.AsyncClient, provider: FakeProvider
) -> None:
    app.dependency_overrides[get_prices] = lambda: PriceTable([])

    response = await client.post(URL, json=CHAT)

    assert response.status_code == 403
    error = response.json()["error"]
    assert error["code"] == "model_not_priced"
    assert "'fast'" in error["message"]
    assert provider.calls == []


async def test_budgets_turned_off_are_not_checked(
    settings: Settings, provider: FakeProvider
) -> None:
    app = create_app(settings.model_copy(update={"budgets": BudgetSettings(enabled=False)}))
    app.dependency_overrides[authenticate] = lambda: principal(DAILY)
    app.dependency_overrides[get_providers] = lambda: {"mock": provider}
    transport = httpx2.ASGITransport(app=app)
    async with (
        app.router.lifespan_context(app),
        httpx2.AsyncClient(transport=transport, base_url="http://testserver") as client,
    ):
        response = await client.post(URL, json=CHAT)

    assert response.status_code == 200
    assert app.state.budget_ledger is None
    assert app.state.budget_reaper is None


async def test_the_app_runs_a_reaper_for_its_lifetime(app: FastAPI) -> None:
    async with app.router.lifespan_context(app):
        reaper = app.state.budget_reaper
        assert reaper is not None
        await asyncio.sleep(0)  # let it start
        assert not reaper.done()

    assert reaper.done()  # stopped at shutdown, not left running
    assert not reaper.cancelled()  # asked to stop, and it did: no command cut off
