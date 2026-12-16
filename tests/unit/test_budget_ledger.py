"""Budget accounting without Redis: units, counter keys, the worst-case estimate, and a
settlement that survives Redis failing."""

import asyncio
import logging
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from decimal import Decimal

import pytest
from pydantic import SecretStr
from redis.asyncio import Redis

from gateway.api.budgets import worst_case_cost
from gateway.core.budgets import Budget, BudgetPeriod, BudgetScope
from gateway.core.errors import ModelNotPricedError
from gateway.cost import Price, PriceTable
from gateway.domain import ChatRequest, Message, Role, TextPart
from gateway.limits.budget import (
    BudgetCounters,
    BudgetLedger,
    BudgetReservation,
    describe,
    from_nanos,
    to_nanos,
)
from gateway.limits.reaper import BudgetReaper
from gateway.redis import create_redis_client
from gateway.routing.config import Candidate
from gateway.settings import RedisSettings
from tests.fakes import closed_port

ID = uuid.UUID("3f9a1c0b-7d2e-4a51-9c3b-000000000001")
NOW = datetime(2026, 12, 16, 9, 30, tzinfo=UTC)


def budget(scope: BudgetScope, period: BudgetPeriod) -> Budget:
    return Budget(scope=scope, scope_id=ID, period=period, limit_usd=Decimal(5))


# --- units and keys ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("usd", "nanos"),
    [
        ("0", 0),
        ("1", 1_000_000_000),
        ("0.000000001", 1),
        ("0.0000000011", 2),  # rounded up: an estimate never shrinks
        ("12.345678912", 12_345_678_912),
    ],
)
def test_usd_is_counted_in_whole_nano_dollars(usd: str, nanos: int) -> None:
    assert to_nanos(Decimal(usd)) == nanos


def test_nano_dollars_convert_back_exactly() -> None:
    assert from_nanos(12_345_678_912) == Decimal("12.345678912")


@pytest.mark.parametrize(
    ("scope", "period", "prefix", "described"),
    [
        (
            BudgetScope.KEY,
            BudgetPeriod.DAILY,
            f"bud:key:{ID}:2026-12-16",
            "the daily budget of this API key",
        ),
        (
            BudgetScope.TENANT,
            BudgetPeriod.MONTHLY,
            f"bud:tenant:{ID}:2026-12",
            "the monthly budget of this API key's tenant",
        ),
    ],
)
def test_each_budget_and_period_has_its_own_counters(
    scope: BudgetScope, period: BudgetPeriod, prefix: str, described: str
) -> None:
    counters = BudgetCounters.for_period(budget(scope, period), NOW)

    assert (counters.spent_key, counters.reserved_key) == (f"{prefix}:spent", f"{prefix}:reserved")
    assert describe(counters.budget) == described


# --- the worst case -----------------------------------------------------------------------------


def price(model: str, input_: str, output: str) -> Price:
    return Price(
        provider="mock",
        model=model,
        effective_from=datetime(2026, 1, 1, tzinfo=UTC),
        input_per_mtok=Decimal(input_),
        output_per_mtok=Decimal(output),
        cached_input_per_mtok=Decimal(0),  # the worst case assumes no cache discount
    )


REQUEST = ChatRequest(model="smart", messages=(Message(role=Role.USER, content=(TextPart("hi"),)),))
SMALL, LARGE = Candidate(provider="mock", model="small"), Candidate(provider="mock", model="large")


def test_the_worst_case_is_the_whole_prompt_and_reply_at_the_dearest_candidate() -> None:
    prices = PriceTable([price("small", "1", "2"), price("large", "3", "15")])

    cost = worst_case_cost(
        REQUEST, [SMALL, LARGE], prices, prompt_tokens=1000, max_output_tokens=500, when=NOW
    )

    # large: 1000 x $3 + 500 x $15 per million, with no discount for cached input.
    assert cost == Decimal("0.0105")


def test_a_candidate_without_a_price_makes_the_worst_case_unknown() -> None:
    prices = PriceTable([price("small", "1", "2")])

    with pytest.raises(ModelNotPricedError, match="'smart'"):
        worst_case_cost(
            REQUEST, [SMALL, LARGE], prices, prompt_tokens=10, max_output_tokens=10, when=NOW
        )


# --- settling while Redis is down ---------------------------------------------------------------


@pytest.fixture
async def dead_redis() -> AsyncIterator[Redis]:
    client = create_redis_client(
        RedisSettings(dsn=SecretStr(f"redis://127.0.0.1:{closed_port()}/0"))
    )
    yield client
    await client.aclose()


async def test_a_settlement_redis_refuses_is_logged_not_raised(dead_redis: Redis) -> None:
    counters = BudgetCounters.for_period(budget(BudgetScope.KEY, BudgetPeriod.DAILY), NOW)
    reservation = BudgetReservation(BudgetLedger(dead_redis), "res:x", [counters], 1_000)

    assert await reservation.settle(Decimal("0.5")) is None
    assert reservation.settled  # and not tried again: the reaper releases it instead
    assert reservation.estimate == Decimal("0.000001")


async def test_a_reservation_needs_a_budget(dead_redis: Redis) -> None:
    with pytest.raises(ValueError, match="at least one budget"):
        await BudgetLedger(dead_redis).reserve([], Decimal(1), now=NOW, ttl_s=1, request_id="r")


def test_a_reservation_shows_its_record_and_estimate(dead_redis: Redis) -> None:
    reservation = BudgetReservation(BudgetLedger(dead_redis), "res:x", [], 1_500_000_000)

    assert repr(reservation) == "BudgetReservation('res:x', estimate=1.5)"


# --- the reaper while Redis is down -------------------------------------------------------------


async def test_the_reaper_outlives_a_redis_outage(
    dead_redis: Redis, caplog: pytest.LogCaptureFixture
) -> None:
    reaper = BudgetReaper(dead_redis, interval_s=0.01, batch=10)
    task = asyncio.create_task(reaper.run())
    with caplog.at_level(logging.WARNING, logger="gateway.limits"):
        # A refused connection can take a second to report (on Windows): wait for two.
        for _ in range(500):
            if caplog.text.count("budget_reap_failed") >= 2:
                break
            await asyncio.sleep(0.01)

    assert caplog.text.count("budget_reap_failed") >= 2
    assert not task.done()  # still running, to reap once Redis is back
    reaper.stop()
    await asyncio.wait_for(task, 5)
