"""Daily rollups against a real PostgreSQL: totals equal the raw events' sums, days are
UTC days with midnight counted once, reruns change nothing, late events are picked up,
and only one rollup runs at a time."""

import asyncio
import random
import uuid
from collections import defaultdict
from collections.abc import Iterable
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from typing import Any

import pytest
from sqlalchemy import insert, select, text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from gateway.db import UsageDaily, create_session_factory
from gateway.db import UsageEvent as UsageEventRow
from gateway.usage.rollup import ROLLUP_LOCK_ID, UsageRollup, roll_up
from tests.db.conftest import engine_for

DAY = date(2026, 12, 17)
TENANTS = [uuid.uuid4(), uuid.uuid4()]
KEYS = [uuid.uuid4(), uuid.uuid4()]


def event(created_at: datetime, **changes: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "id": uuid.uuid4(),
        "request_id": "req",
        "created_at": created_at,
        "tenant_id": TENANTS[0],
        "key_id": KEYS[0],
        "alias": "fast",
        "provider": "mock",
        "model": "mock-small",
        "stream": False,
        "status": 200,
        "error_code": None,
        "input_tokens": 10,
        "output_tokens": 5,
        "cached_input_tokens": 0,
        "cost_usd": Decimal("0.000001"),
        "attempts": 1,
        "latency_ms": 100,
    }
    return row | changes


def at(day: date, hour: int = 12, *rest: int) -> datetime:
    return datetime(day.year, day.month, day.day, hour, *rest, tzinfo=UTC)


async def add(sessions: async_sessionmaker[AsyncSession], rows: Iterable[dict[str, Any]]) -> None:
    async with sessions.begin() as session:
        await session.execute(insert(UsageEventRow), list(rows))


async def rollup(
    sessions: async_sessionmaker[AsyncSession], first: date = DAY, last: date = DAY
) -> int | None:
    async with sessions.begin() as session:
        return await roll_up(session, first, last)


Grain = tuple[uuid.UUID, uuid.UUID, date, str]


async def daily(sessions: async_sessionmaker[AsyncSession]) -> dict[Grain, dict[str, Any]]:
    async with sessions() as session:
        found = await session.scalars(select(UsageDaily))
        return {
            (r.tenant_id, r.key_id, r.day, r.alias): {
                "requests": r.requests,
                "errors": r.errors,
                "input_tokens": r.input_tokens,
                "output_tokens": r.output_tokens,
                "cached_input_tokens": r.cached_input_tokens,
                "cost_usd": r.cost_usd,
            }
            for r in found
        }


def expected(rows: Iterable[dict[str, Any]]) -> dict[Grain, dict[str, Any]]:
    """The rollup, computed independently, in Python."""
    totals: dict[Grain, dict[str, Any]] = defaultdict(
        lambda: (
            dict.fromkeys(
                ("requests", "errors", "input_tokens", "output_tokens", "cached_input_tokens"), 0
            )
            | {"cost_usd": Decimal(0)}
        )
    )
    for row in rows:
        grain = (
            row["tenant_id"],
            row["key_id"],
            row["created_at"].astimezone(UTC).date(),
            row["alias"],
        )
        total = totals[grain]
        total["requests"] += 1
        total["errors"] += row["status"] >= 400 or row["error_code"] is not None
        for name in ("input_tokens", "output_tokens", "cached_input_tokens"):
            total[name] += row[name]
        total["cost_usd"] += row["cost_usd"] or 0
    return dict(totals)


def random_events(rng: random.Random, count: int, days: list[date]) -> list[dict[str, Any]]:
    rows = []
    for _ in range(count):
        day = rng.choice(days)
        # Often right at a day's edges, where an off-by-one would show.
        offset = rng.choice(
            [timedelta(0), timedelta(microseconds=1), timedelta(days=1, microseconds=-1)]
            + [timedelta(seconds=rng.randrange(86_400))] * 3
        )
        status = rng.choice([200, 200, 200, 400, 429, 502])
        input_tokens = rng.randrange(0, 5000)
        rows.append(
            event(
                at(day, 0) + offset,
                tenant_id=rng.choice(TENANTS),
                key_id=rng.choice(KEYS),
                alias=rng.choice(["fast", "smart"]),
                status=status,
                # A 200 can still be an error: a stream that failed after it started.
                error_code=rng.choice([None, None, "upstream_error"]) if status == 200 else "x",
                input_tokens=input_tokens,
                output_tokens=rng.randrange(0, 5000),
                cached_input_tokens=rng.randrange(0, input_tokens + 1),
                # Unpriced models leave the cost unknown: it adds nothing.
                cost_usd=rng.choice([None, Decimal(rng.randrange(0, 10**9)) / Decimal(10**9)]),
            )
        )
    return rows


# --- the totals ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [1, 2, 3])
async def test_rollup_totals_equal_the_raw_sums(
    sessions: async_sessionmaker[AsyncSession], seed: int
) -> None:
    days = [DAY - timedelta(days=1), DAY, DAY + timedelta(days=1)]
    rows = random_events(random.Random(seed), 400, days)
    await add(sessions, rows)

    written = await rollup(sessions, days[0], days[-1])

    assert await daily(sessions) == expected(rows)
    assert written == len(expected(rows))


async def test_midnight_belongs_to_the_new_day(sessions: async_sessionmaker[AsyncSession]) -> None:
    last_moment = at(DAY, 23, 59, 59, 999_999)
    midnight = at(DAY + timedelta(days=1), 0)
    await add(sessions, [event(last_moment), event(midnight)])

    await rollup(sessions, DAY, DAY + timedelta(days=1))

    totals = await daily(sessions)
    assert {day: t["requests"] for (_, _, day, _), t in totals.items()} == {
        DAY: 1,
        DAY + timedelta(days=1): 1,
    }


async def test_days_are_utc_whatever_the_sessions_time_zone(
    migrated_dsn: str, db_engine: AsyncEngine
) -> None:
    # Kolkata is UTC+5:30: 20:00 UTC there is already tomorrow.
    engine = create_async_engine(
        migrated_dsn, connect_args={"server_settings": {"timezone": "Asia/Kolkata"}}
    )
    sessions = create_session_factory(engine)
    try:
        await add(sessions, [event(at(DAY, 20))])
        await rollup(sessions, DAY, DAY + timedelta(days=1))
        assert [day for (_, _, day, _) in await daily(sessions)] == [DAY]
    finally:
        await engine.dispose()


# --- reruns, late events, the range ----------------------------------------------------------


async def test_rolling_up_again_changes_nothing(sessions: async_sessionmaker[AsyncSession]) -> None:
    rows = [event(at(DAY)) for _ in range(5)]
    await add(sessions, rows)

    await rollup(sessions)
    first = await daily(sessions)
    await rollup(sessions)

    assert await daily(sessions) == first == expected(rows)


async def test_events_written_late_are_counted_on_the_next_rollup(
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    early = [event(at(DAY, 9)) for _ in range(3)]
    await add(sessions, early)
    await rollup(sessions)

    late = [event(at(DAY, 8), output_tokens=100)]  # earlier that day, written only now
    await add(sessions, late)
    await rollup(sessions)

    assert await daily(sessions) == expected(early + late)


async def test_days_outside_the_range_are_left_alone(
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    yesterday = DAY - timedelta(days=1)
    await add(sessions, [event(at(yesterday))])
    await rollup(sessions, yesterday, yesterday)
    await add(sessions, [event(at(yesterday)), event(at(DAY))])  # after its last rollup

    await rollup(sessions, DAY, DAY)

    requests = {day: t["requests"] for (_, _, day, _), t in (await daily(sessions)).items()}
    assert requests == {yesterday: 1, DAY: 1}  # yesterday's late event waits for its range


# --- one rollup at a time -----------------------------------------------------------------------


async def test_a_rollup_waits_its_turn_while_another_holds_the_lock(
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    await add(sessions, [event(at(DAY))])
    async with sessions.begin() as holder:
        await holder.execute(text("SELECT pg_advisory_xact_lock(:id)"), {"id": ROLLUP_LOCK_ID})

        assert await rollup(sessions) is None
        assert await daily(sessions) == {}

    assert await rollup(sessions) == 1  # released with the holder's transaction


# --- run by the worker ----------------------------------------------------------------------------


def scheduled(sessions: async_sessionmaker[AsyncSession]) -> UsageRollup:
    return UsageRollup(sessions, interval_s=0.05, lookback_days=1, today=lambda: DAY)


async def test_each_round_covers_today_and_the_lookback(
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    rows = [event(at(DAY - timedelta(days=d))) for d in range(3)]
    await add(sessions, rows)

    await scheduled(sessions).run_once()

    assert await daily(sessions) == expected(rows[:2])  # today and yesterday, not before


async def test_run_rolls_up_until_stopped_and_outlasts_an_outage(
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    nowhere = engine_for("postgresql+asyncpg://u:p@127.0.0.1:1/none")
    usage = scheduled(create_session_factory(nowhere))
    task = asyncio.create_task(usage.run())
    await asyncio.sleep(0.2)  # several failed rounds
    assert not task.done()

    rows = [event(at(DAY))]
    await add(sessions, rows)
    usage._sessions = sessions  # the database is back

    async def rolled_up() -> None:
        while not await daily(sessions):  # noqa: ASYNC110
            await asyncio.sleep(0.02)

    await asyncio.wait_for(rolled_up(), 5)
    usage.stop()
    await asyncio.wait_for(task, 2)
    await nowhere.dispose()

    assert await daily(sessions) == expected(rows)
