"""The reaper against a real Redis: a request that dies after reserving must not hold
its budget forever, and only one instance reaps at a time."""

import asyncio
import logging
import uuid
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest
from redis.asyncio import Redis

from gateway.core.budgets import Budget, BudgetPeriod, BudgetScope
from gateway.limits.budget import (
    RESERVATION_INDEX,
    BudgetCounters,
    BudgetLedger,
    BudgetReservation,
)
from gateway.limits.reaper import LOCK_KEY, RELEASE_LOCK, BudgetReaper, Reaped

NOW = datetime.now(UTC)
DAILY = Budget(
    scope=BudgetScope.KEY,
    scope_id=uuid.UUID(int=2),
    period=BudgetPeriod.DAILY,
    limit_usd=Decimal(1),
)
SHORT = 0.05  # seconds until a reservation counts as abandoned


@pytest.fixture
def ledger(redis_client: Redis) -> BudgetLedger:
    return BudgetLedger(redis_client)


@pytest.fixture
def reaper(redis_client: Redis) -> BudgetReaper:
    return BudgetReaper(redis_client, interval_s=0.05, batch=100)


async def reserve(
    ledger: BudgetLedger,
    estimate: str,
    *,
    ttl_s: float = SHORT,
    request_id: str = "req-1",
    budget: Budget = DAILY,
    now: datetime = NOW,
) -> BudgetReservation:
    return await ledger.reserve(
        [budget], Decimal(estimate), now=now, ttl_s=ttl_s, request_id=request_id
    )


async def counters(ledger: BudgetLedger) -> tuple[Decimal, Decimal]:
    return await ledger.counters(BudgetCounters.for_period(DAILY, NOW))


async def abandon() -> None:
    """Let reservations made with ttl_s=SHORT pass their time."""
    await asyncio.sleep(SHORT * 2)


async def test_a_reservation_whose_request_died_is_released(
    ledger: BudgetLedger, reaper: BudgetReaper, redis_client: Redis
) -> None:
    # The request reserved the whole budget, then its gateway crashed: no settle.
    crashed = await reserve(ledger, "1", request_id="req-crashed")
    assert await counters(ledger) == (Decimal(0), Decimal(1))
    await abandon()

    reaped = await reaper.reap_once()

    assert reaped == [Reaped(crashed.record, "req-crashed", Decimal(1))]
    assert await counters(ledger) == (Decimal(0), Decimal(0))
    assert not await redis_client.exists(crashed.record)
    assert await redis_client.zcard(RESERVATION_INDEX) == 0
    await reserve(ledger, "1")  # the capacity is back


async def test_each_released_reservation_is_logged(
    ledger: BudgetLedger, reaper: BudgetReaper, caplog: pytest.LogCaptureFixture
) -> None:
    crashed = await reserve(ledger, "0.25", request_id="req-crashed")
    await abandon()

    with caplog.at_level(logging.WARNING, logger="gateway.limits"):
        await reaper.reap_once()

    assert "budget_reservation_reaped" in caplog.text
    assert crashed.record in caplog.text
    assert "req-crashed" in caplog.text
    assert "0.25" in caplog.text


async def test_a_reservation_still_within_its_time_is_left_alone(
    ledger: BudgetLedger, reaper: BudgetReaper
) -> None:
    await reserve(ledger, "0.5", ttl_s=60)  # a slow request, still running

    assert await reaper.reap_once() == []
    assert await counters(ledger) == (Decimal(0), Decimal("0.5"))


async def test_a_settled_reservation_leaves_nothing_to_reap(
    ledger: BudgetLedger, reaper: BudgetReaper, redis_client: Redis
) -> None:
    reservation = await reserve(ledger, "0.5")
    await reservation.settle(Decimal("0.1"))
    await abandon()

    assert await reaper.reap_once() == []
    assert await redis_client.zcard(RESERVATION_INDEX) == 0
    assert await counters(ledger) == (Decimal("0.1"), Decimal(0))


async def test_a_request_settling_after_the_reaper_is_charged_but_not_released_again(
    ledger: BudgetLedger, reaper: BudgetReaper
) -> None:
    slow = await reserve(ledger, "0.5")
    other = await reserve(ledger, "0.3", ttl_s=60)  # still running
    await abandon()
    await reaper.reap_once()  # releases `slow`, which outlived its time

    released = await slow.settle(Decimal("0.2"))

    assert released is False
    # The spend is charged; `other`'s reservation is untouched by the late settle.
    assert await counters(ledger) == (Decimal("0.2"), Decimal("0.3"))
    await other.settle(Decimal(0))


async def test_a_backlog_is_reaped_in_batches(ledger: BudgetLedger, redis_client: Redis) -> None:
    for _ in range(5):
        await reserve(ledger, "0.1")
    await abandon()

    reaped = await BudgetReaper(redis_client, interval_s=1, batch=2).reap_once()

    assert reaped is not None
    assert len(reaped) == 5
    assert await counters(ledger) == (Decimal(0), Decimal(0))


async def test_a_counter_already_expired_is_not_brought_back(
    ledger: BudgetLedger, reaper: BudgetReaper, redis_client: Redis
) -> None:
    await reserve(ledger, "0.5")
    reserved_key = BudgetCounters.for_period(DAILY, NOW).reserved_key
    await redis_client.delete(reserved_key)  # its period ended long ago
    await abandon()

    reaped = await reaper.reap_once()

    assert reaped is not None
    assert len(reaped) == 1
    assert not await redis_client.exists(reserved_key)  # not recreated at -0.5


async def test_only_the_instance_holding_the_lock_reaps(
    ledger: BudgetLedger, reaper: BudgetReaper, redis_client: Redis
) -> None:
    await reserve(ledger, "0.5")
    await abandon()
    await redis_client.set(LOCK_KEY, "another-instance", px=10_000)

    assert await reaper.reap_once() is None
    assert await counters(ledger) == (Decimal(0), Decimal("0.5"))  # nothing reaped
    assert await redis_client.get(LOCK_KEY) == b"another-instance"  # and not stolen


async def test_the_lock_is_released_after_a_round(
    reaper: BudgetReaper, redis_client: Redis
) -> None:
    await reaper.reap_once()

    assert not await redis_client.exists(LOCK_KEY)
    assert await reaper.reap_once() == []  # the next round gets it again


async def test_a_lock_is_only_released_by_its_holder(redis_client: Redis) -> None:
    # Ours expired mid-round and another instance took it: releasing must leave theirs.
    await redis_client.set(LOCK_KEY, "theirs", px=10_000)

    assert await RELEASE_LOCK(redis_client, keys=[LOCK_KEY], args=["ours"]) == 0
    assert await redis_client.get(LOCK_KEY) == b"theirs"
    assert await RELEASE_LOCK(redis_client, keys=[LOCK_KEY], args=["theirs"]) == 1


async def test_concurrent_reapers_release_each_reservation_once(
    ledger: BudgetLedger, redis_client: Redis
) -> None:
    for _ in range(10):
        await reserve(ledger, "0.1")
    await abandon()
    reapers = [BudgetReaper(redis_client, interval_s=1, batch=3) for _ in range(5)]

    rounds = await asyncio.gather(*(r.reap_once() for r in reapers))

    released = [item for reaped in rounds if reaped for item in reaped]
    assert len(released) == 10
    assert len({item.record for item in released}) == 10
    assert await counters(ledger) == (Decimal(0), Decimal(0))


async def test_the_running_reaper_restores_capacity_on_its_own(
    ledger: BudgetLedger, reaper: BudgetReaper
) -> None:
    await reserve(ledger, "1")
    task = asyncio.create_task(reaper.run())
    try:
        for _ in range(50):
            if await counters(ledger) == (Decimal(0), Decimal(0)):
                break
            await asyncio.sleep(0.02)
        assert await counters(ledger) == (Decimal(0), Decimal(0))
    finally:
        reaper.stop()
        await asyncio.wait_for(task, 5)


async def test_a_stopped_reaper_returns_without_waiting_out_its_interval(
    redis_client: Redis,
) -> None:
    reaper = BudgetReaper(redis_client, interval_s=3600, batch=10)
    task = asyncio.create_task(reaper.run())
    await asyncio.sleep(0.05)  # asleep for an hour before its first round

    reaper.stop()

    await asyncio.wait_for(task, 1)


async def test_a_reservation_across_midnight_is_released_from_its_own_day(
    ledger: BudgetLedger, reaper: BudgetReaper
) -> None:
    yesterday = NOW - timedelta(days=1)
    await reserve(ledger, "0.5", now=yesterday)
    await abandon()

    await reaper.reap_once()

    assert await ledger.counters(BudgetCounters.for_period(DAILY, yesterday)) == (
        Decimal(0),
        Decimal(0),
    )
