"""Tenants and keys against a real PostgreSQL."""

import uuid
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from gateway.db import ApiKey, Tenant


def make_key(tenant: Tenant, prefix: str = "k1") -> ApiKey:
    return ApiKey(tenant_id=tenant.id, name="ci", prefix=prefix, key_hash=bytes(32))


async def test_create_and_read_a_tenant(sessions: async_sessionmaker[AsyncSession]) -> None:
    async with sessions() as session:
        tenant = Tenant(name="acme")
        session.add(tenant)
        await session.commit()

    # A new session: the row comes back from Postgres, not from the identity map.
    async with sessions() as session:
        loaded = await session.scalar(select(Tenant).where(Tenant.name == "acme"))

    assert loaded is not None
    assert loaded.id == tenant.id
    assert loaded.created_at.tzinfo is not None
    assert abs(datetime.now(UTC) - loaded.created_at) < timedelta(minutes=1)


async def test_create_and_look_up_a_key_by_prefix(
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    async with sessions() as session:
        tenant = Tenant(name="acme")
        session.add(tenant)
        await session.flush()  # the id default runs at flush: the tenant has no id before
        session.add(make_key(tenant, prefix="abcd1234"))
        await session.commit()

    async with sessions() as session:
        row = (
            await session.execute(
                select(ApiKey, Tenant)
                .join(Tenant, ApiKey.tenant_id == Tenant.id)
                .where(ApiKey.prefix == "abcd1234")
            )
        ).one()

    key, owner = row
    assert owner.name == "acme"
    assert key.key_hash == bytes(32)
    assert (key.expires_at, key.revoked_at, key.last_used_at) == (None, None, None)


async def test_tenant_names_are_unique(sessions: async_sessionmaker[AsyncSession]) -> None:
    async with sessions() as session:
        session.add(Tenant(name="acme"))
        await session.commit()

    async with sessions() as session:
        session.add(Tenant(name="acme"))
        with pytest.raises(IntegrityError, match="uq_tenants_name"):
            await session.commit()


async def test_key_prefixes_are_unique_across_tenants(
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    async with sessions() as session:
        first, second = Tenant(name="a"), Tenant(name="b")
        session.add_all([first, second])
        await session.flush()
        session.add(make_key(first, prefix="same"))
        await session.commit()

        session.add(make_key(second, prefix="same"))
        with pytest.raises(IntegrityError, match="uq_api_keys_prefix"):
            await session.commit()


async def test_a_key_needs_an_existing_tenant(sessions: async_sessionmaker[AsyncSession]) -> None:
    async with sessions() as session:
        session.add(ApiKey(tenant_id=uuid.uuid4(), name="ci", prefix="k1", key_hash=bytes(32)))
        with pytest.raises(IntegrityError, match="fk_api_keys_tenant_id_tenants"):
            await session.commit()


async def test_deleting_a_tenant_deletes_its_keys(
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    async with sessions() as session:
        tenant = Tenant(name="acme")
        session.add(tenant)
        await session.flush()
        session.add(make_key(tenant))
        await session.commit()

        await session.delete(tenant)
        await session.commit()

        assert await session.scalar(select(ApiKey)) is None


async def test_uncommitted_work_is_rolled_back_on_close(
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    async with sessions() as session:
        session.add(Tenant(name="half-done"))
        await session.flush()  # sent to Postgres, inside a transaction never committed

    async with sessions() as session:
        assert await session.scalar(select(Tenant)) is None
