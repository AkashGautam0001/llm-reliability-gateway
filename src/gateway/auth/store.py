"""Where API keys are looked up: a protocol, and its PostgreSQL implementation."""

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Protocol

from sqlalchemy import or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from gateway.core.budgets import Budget, BudgetScope
from gateway.db import ApiKey, SpendingBudget, Tenant


@dataclass(frozen=True, slots=True)
class StoredKey:
    """One key's row, joined with its tenant: everything authentication needs."""

    key_id: uuid.UUID
    prefix: str
    key_hash: bytes = field(repr=False)
    tenant_id: uuid.UUID
    tenant_name: str
    expires_at: datetime | None
    revoked_at: datetime | None
    aliases: frozenset[str] = frozenset()
    is_admin: bool = False
    rpm_limit: int | None = None
    # Every budget the key's requests count against: its own and its tenant's.
    budgets: tuple[Budget, ...] = ()


class KeyStore(Protocol):
    async def find(self, prefix: str) -> StoredKey | None:
        """The key with this prefix, revoked or not, or None if there is none."""
        ...

    async def touch(self, key_id: uuid.UUID, at: datetime) -> None:
        """Record that the key was used at ``at``."""
        ...


class SqlKeyStore:
    def __init__(self, sessions: async_sessionmaker[AsyncSession]) -> None:
        self._sessions = sessions

    async def find(self, prefix: str) -> StoredKey | None:
        query = (
            select(ApiKey, Tenant.name)
            .join(Tenant, ApiKey.tenant_id == Tenant.id)
            .where(ApiKey.prefix == prefix)  # unique, so one indexed lookup
        )
        async with self._sessions() as session:
            row = (await session.execute(query)).one_or_none()
            if row is None:
                return None
            key, tenant_name = row
            budgets = await self._budgets(session, key)
        return StoredKey(
            key_id=key.id,
            prefix=key.prefix,
            key_hash=key.key_hash,
            tenant_id=key.tenant_id,
            tenant_name=tenant_name,
            expires_at=key.expires_at,
            revoked_at=key.revoked_at,
            aliases=frozenset(key.aliases),
            is_admin=key.is_admin,
            rpm_limit=key.rpm_limit,
            budgets=budgets,
        )

    @staticmethod
    async def _budgets(session: AsyncSession, key: ApiKey) -> tuple[Budget, ...]:
        """The tenant's budgets and the key's own: one query on the tenant_id index.

        Loaded with the key, so they are cached with it: a request pays nothing extra
        for them, and a changed budget takes effect within the auth cache's TTL.
        """
        query = (
            select(SpendingBudget)
            .where(SpendingBudget.tenant_id == key.tenant_id)
            .where(or_(SpendingBudget.key_id.is_(None), SpendingBudget.key_id == key.id))
            .order_by(SpendingBudget.scope, SpendingBudget.period)
        )
        return tuple(
            Budget(
                scope=row.scope,
                scope_id=row.tenant_id if row.scope is BudgetScope.TENANT else key.id,
                period=row.period,
                limit_usd=row.limit_usd,
            )
            for row in await session.scalars(query)
        )

    async def touch(self, key_id: uuid.UUID, at: datetime) -> None:
        # Never moves last_used_at backwards, should two gateway instances race.
        statement = (
            update(ApiKey)
            .where(ApiKey.id == key_id)
            .where(or_(ApiKey.last_used_at.is_(None), ApiKey.last_used_at < at))
            .values(last_used_at=at)
        )
        async with self._sessions() as session:
            await session.execute(statement)
            await session.commit()
