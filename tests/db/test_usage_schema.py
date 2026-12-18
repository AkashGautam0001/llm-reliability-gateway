"""The usage tables against a real PostgreSQL: inserts that are safe to repeat, the
constraints that keep rows sane, and the daily rollup's upsert key."""

import uuid
from datetime import UTC, date, datetime
from decimal import Decimal
from typing import Any

import pytest
from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from gateway.db import UsageDaily, UsageEvent

TENANT, KEY = uuid.uuid4(), uuid.uuid4()


def event(**changes: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "id": uuid.uuid4(),
        "request_id": "req-1",
        "created_at": datetime(2026, 12, 17, 9, 30, tzinfo=UTC),
        "tenant_id": TENANT,
        "key_id": KEY,
        "alias": "fast",
        "provider": "mock",
        "model": "mock-small",
        "stream": False,
        "status": 200,
        "input_tokens": 5,
        "output_tokens": 4,
        "cost_usd": Decimal("0.0000021"),
        "attempts": 1,
        "latency_ms": 120,
    }
    return row | changes


async def insert_event(session: AsyncSession, row: dict[str, Any]) -> int:
    """Insert as the usage worker will: a row already there is skipped. Returns how many
    rows were inserted."""
    statement = insert(UsageEvent).values(row).on_conflict_do_nothing(index_elements=["id"])
    result = await session.execute(statement)
    return result.rowcount  # type: ignore[attr-defined,no-any-return]


async def count_events(session: AsyncSession) -> int:
    return await session.scalar(select(func.count()).select_from(UsageEvent)) or 0


async def test_inserting_the_same_event_twice_keeps_one_row(
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    row = event()
    async with sessions() as session:
        inserted = [await insert_event(session, row) for _ in range(2)]
        await session.commit()

        assert inserted == [1, 0]
        assert await count_events(session) == 1


async def test_two_requests_sharing_a_client_request_id_keep_both_rows(
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    """A client may reuse its X-Request-Id: each request's usage still counts."""
    async with sessions() as session:
        await insert_event(session, event(request_id="client-trace-7"))
        await insert_event(session, event(request_id="client-trace-7"))
        await session.commit()

        assert await count_events(session) == 2


async def test_defaults_and_nullable_columns(sessions: async_sessionmaker[AsyncSession]) -> None:
    """An error before any provider was called: no provider, model, tokens or cost."""
    row = event(provider=None, model=None, status=429, error_code="rate_limited")
    for column in ("input_tokens", "output_tokens", "cost_usd", "attempts"):
        del row[column]
    async with sessions() as session:
        await insert_event(session, row)
        await session.commit()
        stored = await session.get(UsageEvent, row["id"])

    assert stored is not None
    assert (stored.input_tokens, stored.output_tokens, stored.cached_input_tokens) == (0, 0, 0)
    assert (stored.attempts, stored.usage_estimated, stored.fallback_used) == (0, False, False)
    assert stored.cost_usd is None
    assert stored.created_at == row["created_at"]  # the gateway's time, kept exactly


async def test_events_need_no_tenant_or_key_row(sessions: async_sessionmaker[AsyncSession]) -> None:
    """No foreign keys: usage for a key deleted since is still written, and kept."""
    async with sessions() as session:
        assert await insert_event(session, event(tenant_id=uuid.uuid4(), key_id=uuid.uuid4())) == 1
        await session.commit()


@pytest.mark.parametrize(
    ("changes", "constraint"),
    [
        ({"output_tokens": -1}, "ck_usage_events_tokens_non_negative"),
        ({"cached_input_tokens": 6}, "ck_usage_events_cached_within_input"),
        ({"cost_usd": Decimal("-0.01")}, "ck_usage_events_cost_non_negative"),
    ],
    ids=["negative-tokens", "cached-over-input", "negative-cost"],
)
async def test_impossible_usage_is_rejected(
    sessions: async_sessionmaker[AsyncSession], changes: dict[str, Any], constraint: str
) -> None:
    async with sessions() as session:
        with pytest.raises(IntegrityError, match=constraint):
            await insert_event(session, event(**changes))


async def test_cost_keeps_nano_dollar_precision(sessions: async_sessionmaker[AsyncSession]) -> None:
    row = event(cost_usd=Decimal("123.456789012"))
    async with sessions() as session:
        await insert_event(session, row)
        await session.commit()
        stored = await session.get(UsageEvent, row["id"])

    assert stored is not None
    assert stored.cost_usd == Decimal("123.456789012")


async def add_to_day(
    session: AsyncSession, day: date, alias: str, requests: int, cost: str
) -> None:
    """The rollup's upsert: a new (tenant, key, day, alias) row, or add to the one there."""
    values = {
        "tenant_id": TENANT,
        "key_id": KEY,
        "day": day,
        "alias": alias,
        "requests": requests,
        "cost_usd": Decimal(cost),
    }
    statement = insert(UsageDaily).values(values)
    statement = statement.on_conflict_do_update(
        index_elements=["tenant_id", "key_id", "day", "alias"],
        set_={
            "requests": UsageDaily.requests + statement.excluded.requests,
            "cost_usd": UsageDaily.cost_usd + statement.excluded.cost_usd,
        },
    )
    await session.execute(statement)


async def test_daily_rows_are_one_per_tenant_key_day_and_alias(
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    day = date(2026, 12, 17)
    async with sessions() as session:
        await add_to_day(session, day, "fast", 2, "0.5")
        await add_to_day(session, day, "fast", 3, "0.25")
        await add_to_day(session, day, "smart", 1, "1")
        await add_to_day(session, date(2026, 12, 18), "fast", 1, "1")
        await session.commit()
        rows = (
            await session.scalars(select(UsageDaily).order_by(UsageDaily.day, UsageDaily.alias))
        ).all()

    assert [(r.day.day, r.alias, r.requests, r.cost_usd) for r in rows] == [
        (17, "fast", 5, Decimal("0.75")),
        (17, "smart", 1, Decimal("1")),
        (18, "fast", 1, Decimal("1")),
    ]
    assert all(r.errors == 0 and r.input_tokens == 0 for r in rows)
