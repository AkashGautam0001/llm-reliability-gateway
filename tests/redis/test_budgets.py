"""Spending budgets against a real Redis: reserve the worst case, settle the real cost.

The ledger first, then the chat endpoint around it. The properties that matter: a
reservation holds budget so concurrent requests can't overcommit it, a refusal holds
nothing anywhere, and once settled a budget has been charged exactly what was spent.
"""

import asyncio
import uuid
from collections.abc import AsyncIterator, Iterator
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import httpx2
import pytest
from fastapi import FastAPI
from redis.asyncio import Redis

from gateway.api.dependencies import authenticate, get_prices, get_providers
from gateway.auth.principal import ALL_ALIASES, Principal, Scopes
from gateway.core.budgets import Budget, BudgetPeriod, BudgetScope
from gateway.core.errors import BudgetExceededError
from gateway.cost import Price, PriceTable
from gateway.domain import ErrorCategory, ProviderError
from gateway.limits.budget import (
    COUNTER_GRACE,
    RESERVATION_INDEX,
    BudgetCounters,
    BudgetLedger,
    BudgetReservation,
)
from gateway.main import create_app
from gateway.settings import RedisSettings, Settings
from tests.fakes import FakeProvider

# Today, not a fixed date: Redis expires a past period's counters by its own clock.
NOW = datetime.now(UTC).replace(hour=12, minute=0, second=0, microsecond=0)
TENANT, KEY = uuid.UUID(int=1), uuid.UUID(int=2)


def budget(
    limit: str, scope: BudgetScope = BudgetScope.KEY, period: BudgetPeriod = BudgetPeriod.DAILY
) -> Budget:
    return Budget(
        scope=scope,
        scope_id=KEY if scope is BudgetScope.KEY else TENANT,
        period=period,
        limit_usd=Decimal(limit),
    )


@pytest.fixture
def ledger(redis_client: Redis) -> BudgetLedger:
    return BudgetLedger(redis_client)


async def counters(ledger: BudgetLedger, b: Budget, now: datetime = NOW) -> tuple[Decimal, Decimal]:
    return await ledger.counters(BudgetCounters.for_period(b, now))


async def reserve(
    ledger: BudgetLedger, budgets: list[Budget], estimate: str, now: datetime = NOW
) -> BudgetReservation:
    return await ledger.reserve(budgets, Decimal(estimate), now=now, ttl_s=60, request_id="req-1")


# --- the ledger ---------------------------------------------------------------------------------


async def test_a_reservation_holds_its_estimate_until_settled_to_the_real_cost(
    ledger: BudgetLedger,
) -> None:
    daily = budget("10")

    reservation = await reserve(ledger, [daily], "0.25")
    assert await counters(ledger, daily) == (Decimal(0), Decimal("0.25"))
    released = await reservation.settle(Decimal("0.000013"))

    assert released is True
    assert await counters(ledger, daily) == (Decimal("0.000013"), Decimal(0))


async def test_every_budget_that_covers_the_request_is_charged(ledger: BudgetLedger) -> None:
    budgets = [
        budget("10"),
        budget("100", period=BudgetPeriod.MONTHLY),
        budget("50", scope=BudgetScope.TENANT),
        budget("500", scope=BudgetScope.TENANT, period=BudgetPeriod.MONTHLY),
    ]

    reservation = await reserve(ledger, budgets, "1")
    await reservation.settle(Decimal("0.4"))

    for b in budgets:
        assert await counters(ledger, b) == (Decimal("0.4"), Decimal(0))


async def test_reservations_hold_budget_against_concurrent_requests(ledger: BudgetLedger) -> None:
    daily = budget("1")
    await reserve(ledger, [daily], "0.6")  # in flight, not settled

    with pytest.raises(BudgetExceededError):
        await reserve(ledger, [daily], "0.6")  # would fit in spent alone (0), not with it


async def test_an_estimate_that_exactly_fills_the_budget_fits(ledger: BudgetLedger) -> None:
    daily = budget("1")
    first = await reserve(ledger, [daily], "0.4")
    await first.settle(Decimal("0.4"))

    await reserve(ledger, [daily], "0.6")  # 0.4 spent + 0.6 = the cap, not over it

    assert await counters(ledger, daily) == (Decimal("0.4"), Decimal("0.6"))


async def test_a_refusal_reserves_nothing_on_any_budget(ledger: BudgetLedger) -> None:
    roomy, tight = budget("100"), budget("1", scope=BudgetScope.TENANT)

    with pytest.raises(BudgetExceededError) as refused:
        await reserve(ledger, [roomy, tight], "2")

    assert await counters(ledger, roomy) == (Decimal(0), Decimal(0))
    assert await counters(ledger, tight) == (Decimal(0), Decimal(0))
    assert refused.value.message == (
        "Spending budget reached: the daily budget of this API key's tenant ($1) has $1 left,"
        " and this request may cost up to $2. A lower max_tokens lowers that worst case."
    )


async def test_the_refusal_says_what_is_left(ledger: BudgetLedger) -> None:
    daily = budget("1")
    spent = await reserve(ledger, [daily], "0.75")
    await spent.settle(Decimal("0.7"))

    with pytest.raises(BudgetExceededError, match=r"has \$0.3 left"):
        await reserve(ledger, [daily], "0.5")


async def test_only_the_first_settlement_counts(ledger: BudgetLedger) -> None:
    daily = budget("10")
    reservation = await reserve(ledger, [daily], "1")

    await reservation.settle(Decimal("0.5"))
    assert await reservation.settle(Decimal("0.5")) is None

    assert await counters(ledger, daily) == (Decimal("0.5"), Decimal(0))


async def test_a_reservation_already_released_is_not_released_twice(
    ledger: BudgetLedger, redis_client: Redis
) -> None:
    daily = budget("10")
    reservation = await reserve(ledger, [daily], "1")
    await reserve(ledger, [daily], "2")  # another request, still in flight
    await redis_client.delete(reservation.record)  # released by someone else meanwhile

    released = await reservation.settle(Decimal("0.5"))

    assert released is False
    # The other request's reservation is untouched, and the spend is still charged.
    assert await counters(ledger, daily) == (Decimal("0.5"), Decimal("3"))


async def test_settling_at_zero_releases_everything(ledger: BudgetLedger) -> None:
    daily = budget("10")
    reservation = await reserve(ledger, [daily], "1")

    await reservation.settle(Decimal(0))

    assert await counters(ledger, daily) == (Decimal(0), Decimal(0))


async def test_the_reservation_record_lists_what_a_reaper_must_release(
    ledger: BudgetLedger, redis_client: Redis
) -> None:
    daily = budget("10")
    reservation = await reserve(ledger, [daily], "0.000000001")

    record = await redis_client.hgetall(reservation.record)
    assert record == {
        b"estimate": b"1",
        b"request_id": b"req-1",
        b"reserved_keys": BudgetCounters.for_period(daily, NOW).reserved_key.encode(),
    }
    # Indexed by when it counts as abandoned: 60 s from now (the ttl_s it was given).
    abandoned_at = await redis_client.zscore(RESERVATION_INDEX, reservation.record)
    assert abandoned_at is not None
    seconds, micros = await redis_client.time()
    assert abandoned_at - (seconds * 1000 + micros // 1000) == pytest.approx(60_000, abs=1_000)
    # The record outlives that, so the reaper can still read it then.
    assert await redis_client.pttl(reservation.record) > 60_000
    await reservation.settle(Decimal(0))
    assert not await redis_client.exists(reservation.record)
    assert await redis_client.zcard(RESERVATION_INDEX) == 0


async def test_counters_expire_a_grace_period_after_their_period_ends(
    ledger: BudgetLedger, redis_client: Redis
) -> None:
    daily = budget("10")
    reservation = await reserve(ledger, [daily], "1")
    await reservation.settle(Decimal("0.5"))

    c = BudgetCounters.for_period(daily, NOW)
    midnight = NOW.replace(hour=0) + timedelta(days=1)
    expected_ms = int((midnight + COUNTER_GRACE).timestamp() * 1000)
    assert await redis_client.pexpiretime(c.spent_key) == expected_ms
    assert await redis_client.pexpiretime(c.reserved_key) == expected_ms


async def test_a_new_period_starts_from_zero(ledger: BudgetLedger) -> None:
    daily = budget("1")
    spent = await reserve(ledger, [daily], "1")
    await spent.settle(Decimal("1"))  # today's budget is gone
    tomorrow = NOW + timedelta(days=1)

    await reserve(ledger, [daily], "1", now=tomorrow)

    assert await counters(ledger, daily, tomorrow) == (Decimal(0), Decimal(1))


async def test_concurrent_reservations_never_overcommit(ledger: BudgetLedger) -> None:
    daily = budget("1")

    results = await asyncio.gather(
        *(reserve(ledger, [daily], "0.3") for _ in range(20)), return_exceptions=True
    )

    admitted = [r for r in results if not isinstance(r, BaseException)]
    assert len(admitted) == 3  # 3 x 0.3 fits in 1; a fourth would not
    assert all(isinstance(r, BudgetExceededError) for r in results if r not in admitted)
    assert await counters(ledger, daily) == (Decimal(0), Decimal("0.9"))


# --- through the app ------------------------------------------------------------------------------

URL = "/v1/chat/completions"
# $1000 a million tokens, in or out: a tenth of a cent a token. The fake reports 5 input
# and 4 output tokens, so a served request costs $0.009.
PER_TOKEN = Decimal("0.001")
COST = 9 * PER_TOKEN
PRICES = PriceTable(
    [
        Price(
            provider="mock",
            model="mock-small",  # what the shipped routing serves "fast" with
            effective_from=datetime(2026, 1, 1, tzinfo=UTC),
            input_per_mtok=Decimal(1000),
            output_per_mtok=Decimal(1000),
            cached_input_per_mtok=Decimal(1000),
        )
    ]
)
LIMIT = Decimal("0.1")  # a hundred tokens' worth


def principal(*budgets: Budget) -> Principal:
    return Principal(
        tenant_id=TENANT,
        tenant_name="acme",
        key_id=KEY,
        key_prefix="000000000000",
        scopes=Scopes(aliases=frozenset({ALL_ALIASES})),
        budgets=budgets,
    )


@pytest.fixture
def provider() -> FakeProvider:
    return FakeProvider(name="mock")


@pytest.fixture
def app(redis_settings: RedisSettings, provider: FakeProvider) -> Iterator[FastAPI]:
    app = create_app(Settings(_env_file=None, env="test", redis=redis_settings))
    app.dependency_overrides[authenticate] = lambda: principal(budget(str(LIMIT)))
    app.dependency_overrides[get_providers] = lambda: {"mock": provider}
    app.dependency_overrides[get_prices] = lambda: PRICES
    yield app
    app.dependency_overrides.clear()


@pytest.fixture
async def client(app: FastAPI, redis_client: Redis) -> AsyncIterator[httpx2.AsyncClient]:
    transport = httpx2.ASGITransport(app=app)
    async with (
        app.router.lifespan_context(app),
        httpx2.AsyncClient(transport=transport, base_url="http://testserver") as client,
    ):
        yield client


def chat(max_tokens: int, *, stream: bool = False) -> dict[str, object]:
    return {
        "model": "fast",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": max_tokens,
        "stream": stream,
    }


async def key_budget(redis_client: Redis) -> tuple[Decimal, Decimal]:
    """The key's daily (spent, reserved) today, as the gateway counts it."""
    return await BudgetLedger(redis_client).counters(
        BudgetCounters.for_period(budget(str(LIMIT)), datetime.now(UTC))
    )


@pytest.mark.parametrize("stream", [False, True])
async def test_a_served_request_is_charged_its_cost(
    client: httpx2.AsyncClient, redis_client: Redis, stream: bool
) -> None:
    response = await client.post(URL, json=chat(40, stream=stream))

    assert response.status_code == 200
    _ = response.content  # the stream settles once it has been read to the end
    assert await key_budget(redis_client) == (COST, Decimal(0))
    if not stream:
        assert Decimal(response.headers["x-cost-usd"]) == COST


async def test_a_request_whose_worst_case_does_not_fit_is_refused_before_the_call(
    client: httpx2.AsyncClient, provider: FakeProvider, redis_client: Redis
) -> None:
    await client.post(URL, json=chat(40))  # spends 0.009 of 0.1

    # 95 output tokens alone may cost 0.095, more than the 0.091 left.
    refused = await client.post(URL, json=chat(95))

    assert refused.status_code == 429
    error = refused.json()["error"]
    assert error["code"] == "budget_exceeded"
    assert error["retryable"] is False
    assert "the daily budget of this API key ($0.1) has $0.091 left" in error["message"]
    assert "retry-after" not in refused.headers
    metrics = (await client.get("/metrics")).text
    assert 'gateway_budget_rejections_total{scope="key"} 1.0' in metrics
    assert len(provider.calls) == 1  # the refused request never went upstream
    assert await key_budget(redis_client) == (COST, Decimal(0))


async def test_a_failed_call_costs_nothing(
    client: httpx2.AsyncClient, provider: FakeProvider, redis_client: Redis
) -> None:
    provider.error = ProviderError(ErrorCategory.BAD_REQUEST, "nope", provider="mock")

    response = await client.post(URL, json=chat(40))

    assert response.status_code >= 400
    assert await key_budget(redis_client) == (Decimal(0), Decimal(0))


async def test_concurrent_requests_cannot_spend_past_the_cap_together(
    client: httpx2.AsyncClient, provider: FakeProvider, redis_client: Redis
) -> None:
    # Each may cost up to ~0.047 (its prompt and 40 output tokens): two fit in 0.1, a
    # third doesn't. Slow calls keep all of them in flight together.
    provider.delay_s = 0.2

    responses = await asyncio.gather(*(client.post(URL, json=chat(40)) for _ in range(10)))

    statuses = sorted(r.status_code for r in responses)
    assert statuses == [200, 200] + [429] * 8
    assert len(provider.calls) == 2
    assert await key_budget(redis_client) == (2 * COST, Decimal(0))


async def test_a_key_without_a_budget_leaves_no_counters(
    app: FastAPI, client: httpx2.AsyncClient, redis_client: Redis
) -> None:
    app.dependency_overrides[authenticate] = lambda: principal()

    response = await client.post(URL, json=chat(40))

    assert response.status_code == 200
    assert [key async for key in redis_client.scan_iter(match="bud:*")] == []
    assert [key async for key in redis_client.scan_iter(match="res:*")] == []
