"""SqlKeyStore against a real PostgreSQL."""

from datetime import UTC, datetime, timedelta
from decimal import Decimal

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from gateway.auth.store import SqlKeyStore
from gateway.core.budgets import Budget, BudgetPeriod, BudgetScope
from gateway.db import ApiKey, SpendingBudget, Tenant

T0 = datetime(2026, 12, 14, 12, 0, tzinfo=UTC)


async def add_key(
    sessions: async_sessionmaker[AsyncSession], prefix: str = "0123456789ab"
) -> tuple[Tenant, ApiKey]:
    async with sessions() as session:
        tenant = Tenant(name="acme")
        session.add(tenant)
        await session.flush()
        key = ApiKey(
            tenant_id=tenant.id,
            name="ci",
            prefix=prefix,
            key_hash=b"\x01" * 32,
            expires_at=T0 + timedelta(days=30),
        )
        session.add(key)
        await session.commit()
    return tenant, key


async def last_used(sessions: async_sessionmaker[AsyncSession]) -> datetime | None:
    async with sessions() as session:
        return await session.scalar(select(ApiKey.last_used_at))


async def test_find_returns_the_key_with_its_tenant(
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    tenant, key = await add_key(sessions)

    found = await SqlKeyStore(sessions).find("0123456789ab")

    assert found is not None
    assert (found.key_id, found.prefix, found.key_hash) == (key.id, key.prefix, key.key_hash)
    assert (found.tenant_id, found.tenant_name) == (tenant.id, "acme")
    assert found.expires_at == T0 + timedelta(days=30)
    assert found.revoked_at is None


async def test_find_an_unknown_prefix(sessions: async_sessionmaker[AsyncSession]) -> None:
    await add_key(sessions)

    assert await SqlKeyStore(sessions).find("ffffffffffff") is None


async def test_touch_records_use(sessions: async_sessionmaker[AsyncSession]) -> None:
    _, key = await add_key(sessions)

    await SqlKeyStore(sessions).touch(key.id, T0)

    assert await last_used(sessions) == T0


async def test_touch_never_moves_last_used_backwards(
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    """Two gateway instances may write out of order; the later use must win."""
    _, key = await add_key(sessions)
    store = SqlKeyStore(sessions)

    await store.touch(key.id, T0 + timedelta(minutes=5))
    await store.touch(key.id, T0)

    assert await last_used(sessions) == T0 + timedelta(minutes=5)


async def test_find_returns_the_scopes(sessions: async_sessionmaker[AsyncSession]) -> None:
    _, key = await add_key(sessions)
    async with sessions() as session:
        stored = await session.get_one(ApiKey, key.id)
        stored.aliases = ["fast", "smart"]
        stored.is_admin = True
        await session.commit()

    found = await SqlKeyStore(sessions).find(key.prefix)

    assert found is not None
    assert found.aliases == frozenset({"fast", "smart"})
    assert found.is_admin is True


async def test_a_new_key_has_no_scopes_by_default(
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    """Least privilege: a key that wasn't granted anything can do nothing."""
    _, key = await add_key(sessions)

    found = await SqlKeyStore(sessions).find(key.prefix)

    assert found is not None
    assert (found.aliases, found.is_admin) == (frozenset(), False)


async def test_find_loads_the_budgets_that_cover_the_key(
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    tenant, key = await add_key(sessions)
    async with sessions() as session:
        other = ApiKey(tenant_id=tenant.id, name="other", prefix="ba9876543210", key_hash=bytes(32))
        session.add(other)
        await session.flush()
        session.add_all(
            [
                SpendingBudget(
                    tenant_id=tenant.id,
                    scope=BudgetScope.TENANT,
                    period=BudgetPeriod.MONTHLY,
                    limit_usd=Decimal("100"),
                ),
                SpendingBudget(
                    tenant_id=tenant.id,
                    key_id=key.id,
                    scope=BudgetScope.KEY,
                    period=BudgetPeriod.DAILY,
                    limit_usd=Decimal("0.000000001"),
                ),
                # Another key's budget: not this key's business.
                SpendingBudget(
                    tenant_id=tenant.id,
                    key_id=other.id,
                    scope=BudgetScope.KEY,
                    period=BudgetPeriod.DAILY,
                    limit_usd=Decimal("7"),
                ),
            ]
        )
        await session.commit()

    found = await SqlKeyStore(sessions).find("0123456789ab")

    assert found is not None
    assert found.budgets == (
        Budget(BudgetScope.TENANT, tenant.id, BudgetPeriod.MONTHLY, Decimal("100")),
        Budget(BudgetScope.KEY, key.id, BudgetPeriod.DAILY, Decimal("0.000000001")),
    )
