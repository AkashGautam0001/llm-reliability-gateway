"""The usage repository's SQL against a real PostgreSQL, and the whole read path: events,
rolled up, then reported by ``GET /v1/usage`` with totals equal to the raw sums."""

import uuid
from collections.abc import AsyncIterator
from datetime import date, timedelta
from decimal import Decimal
from typing import Any

import httpx2
import pytest
from fastapi import FastAPI
from sqlalchemy import insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from gateway.api.dependencies import authenticate
from gateway.api.usage import get_usage_repository, today_utc
from gateway.db import ApiKey, Tenant, UsageDaily
from gateway.db import UsageEvent as UsageEventRow
from gateway.main import create_app
from gateway.settings import Settings
from gateway.usage.repository import GroupBy, SqlUsageRepository, UsageTotals
from gateway.usage.rollup import roll_up
from tests.conftest import TEST_PRINCIPAL
from tests.db.test_usage_rollup import at, event

DAY = date(2026, 12, 17)


async def add_tenant_with_key(
    sessions: async_sessionmaker[AsyncSession], prefix: str
) -> tuple[uuid.UUID, uuid.UUID]:
    tenant_id, key_id = uuid.uuid4(), uuid.uuid4()
    async with sessions.begin() as session:
        session.add(Tenant(id=tenant_id, name=f"tenant-{prefix}"))
        await session.flush()
        session.add(
            ApiKey(id=key_id, tenant_id=tenant_id, name="k", prefix=prefix, key_hash=b"\0" * 32)
        )
    return tenant_id, key_id


async def add_daily(sessions: async_sessionmaker[AsyncSession], *rows: dict[str, Any]) -> None:
    async with sessions.begin() as session:
        await session.execute(insert(UsageDaily), list(rows))


def daily(
    tenant_id: uuid.UUID, key_id: uuid.UUID, day: date, alias: str = "fast", **totals: Any
) -> dict[str, Any]:
    row = {
        "tenant_id": tenant_id,
        "key_id": key_id,
        "day": day,
        "alias": alias,
        "requests": 1,
        "errors": 0,
        "input_tokens": 10,
        "output_tokens": 5,
        "cached_input_tokens": 1,
        "cost_usd": Decimal("0.000000001"),
    }
    return row | totals


TENANT, KEY = uuid.uuid4(), uuid.uuid4()


async def test_totals_per_day_within_the_range_in_order(
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    await add_daily(
        sessions,
        daily(TENANT, KEY, DAY, "smart", requests=2, cost_usd=Decimal("1.5")),
        daily(TENANT, KEY, DAY, "fast", errors=1),
        daily(TENANT, KEY, DAY - timedelta(days=1)),
        daily(TENANT, KEY, DAY - timedelta(days=2)),  # before the range
        daily(TENANT, KEY, DAY + timedelta(days=1)),  # after it
    )

    found = await SqlUsageRepository(sessions).totals(
        TENANT, KEY, DAY - timedelta(days=1), DAY, GroupBy.DAY
    )

    assert found == [
        UsageTotals(DAY - timedelta(days=1), 1, 0, 10, 5, 1, Decimal("0.000000001")),
        UsageTotals(DAY, 3, 1, 20, 10, 2, Decimal("1.500000001")),
    ]


async def test_totals_per_model_in_order(sessions: async_sessionmaker[AsyncSession]) -> None:
    await add_daily(
        sessions,
        daily(TENANT, KEY, DAY, "smart"),
        daily(TENANT, KEY, DAY - timedelta(days=1), "smart", requests=4),
        daily(TENANT, KEY, DAY, "fast"),
    )

    found = await SqlUsageRepository(sessions).totals(
        TENANT, KEY, DAY - timedelta(1), DAY, GroupBy.MODEL
    )

    assert [(t.group, t.requests) for t in found] == [("fast", 1), ("smart", 5)]


async def test_only_the_tenants_own_key_is_read(sessions: async_sessionmaker[AsyncSession]) -> None:
    other_tenant = uuid.uuid4()
    await add_daily(
        sessions,
        daily(TENANT, KEY, DAY),
        daily(other_tenant, KEY, DAY, requests=50),  # the same key id, another tenant
        daily(TENANT, uuid.uuid4(), DAY, requests=70),  # the same tenant, another key
    )

    found = await SqlUsageRepository(sessions).totals(TENANT, KEY, DAY, DAY, GroupBy.DAY)

    assert [t.requests for t in found] == [1]


async def test_a_key_is_found_by_prefix_only_in_its_own_tenant(
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    mine_tenant, mine_key = await add_tenant_with_key(sessions, "aaaaaaaaaaaa")
    theirs_tenant, _ = await add_tenant_with_key(sessions, "bbbbbbbbbbbb")
    repository = SqlUsageRepository(sessions)

    assert await repository.key_in_tenant(mine_tenant, "aaaaaaaaaaaa") == mine_key
    assert await repository.key_in_tenant(mine_tenant, "bbbbbbbbbbbb") is None
    assert await repository.key_in_tenant(theirs_tenant, "aaaaaaaaaaaa") is None
    assert await repository.key_in_tenant(mine_tenant, "zzzzzzzzzzzz") is None


# --- the whole read path ------------------------------------------------------------------


@pytest.fixture
async def client(
    settings: Settings, sessions: async_sessionmaker[AsyncSession]
) -> AsyncIterator[httpx2.AsyncClient]:
    app: FastAPI = create_app(settings)
    app.dependency_overrides[authenticate] = lambda: TEST_PRINCIPAL
    app.dependency_overrides[get_usage_repository] = lambda: SqlUsageRepository(sessions)
    app.dependency_overrides[today_utc] = lambda: DAY
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://testserver") as client:
        yield client


async def test_the_report_totals_equal_the_raw_events(
    client: httpx2.AsyncClient, sessions: async_sessionmaker[AsyncSession]
) -> None:
    mine = {"tenant_id": TEST_PRINCIPAL.tenant_id, "key_id": TEST_PRINCIPAL.key_id}
    events = [
        event(at(DAY, 1), **mine, input_tokens=100, cost_usd=Decimal("0.1")),
        event(at(DAY, 2), **mine, alias="smart", status=502, error_code="upstream_error"),
        event(at(DAY - timedelta(days=1), 23, 59), **mine, cost_usd=None),
        event(at(DAY), tenant_id=uuid.uuid4(), key_id=TEST_PRINCIPAL.key_id),  # not ours
    ]
    async with sessions.begin() as session:
        await session.execute(insert(UsageEventRow), events)
    async with sessions.begin() as session:
        await roll_up(session, DAY - timedelta(days=1), DAY)

    response = await client.get("/v1/usage", params={"from": "2026-12-16", "to": "2026-12-17"})

    assert response.status_code == 200
    ours = [e for e in events if e["tenant_id"] == TEST_PRINCIPAL.tenant_id]
    assert response.json()["total"] == {
        "requests": len(ours),
        "errors": 1,
        "input_tokens": sum(e["input_tokens"] for e in ours),
        "output_tokens": sum(e["output_tokens"] for e in ours),
        "cached_input_tokens": 0,
        "cost_usd": str(sum((e["cost_usd"] or 0 for e in ours), Decimal(0)).normalize()),
    }
    assert [(d["day"], d["requests"]) for d in response.json()["data"]] == [
        ("2026-12-16", 1),
        ("2026-12-17", 2),
    ]
