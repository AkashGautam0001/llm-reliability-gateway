"""Reading usage: what ``GET /v1/usage`` asks of the database, behind one interface.

The route depends on ``UsageRepository``, not on SQL: it is tested with an in-memory
one, and the SQL is tested once, here, against a real PostgreSQL.

Everything is read from ``usage_daily``, the rollup, never from raw events: a year of
one key's usage is at most 366 rows per alias. Every query is filtered by tenant *and*
key, so even a key id from another tenant finds nothing.
"""

import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from enum import StrEnum
from typing import Any, Protocol

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from gateway.db import ApiKey, UsageDaily


class GroupBy(StrEnum):
    DAY = "day"
    MODEL = "model"  # the alias the client named, as in its requests


@dataclass(frozen=True, slots=True)
class UsageTotals:
    """What one group of requests used. ``group`` is its day, or its model alias."""

    group: date | str
    requests: int
    errors: int
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int
    cost_usd: Decimal


class UsageRepository(Protocol):
    async def key_in_tenant(self, tenant_id: uuid.UUID, prefix: str) -> uuid.UUID | None:
        """The id of the key with this public prefix, if it belongs to ``tenant_id``."""
        ...

    async def totals(
        self,
        tenant_id: uuid.UUID,
        key_id: uuid.UUID,
        first: date,
        last: date,
        group_by: GroupBy,
    ) -> Sequence[UsageTotals]:
        """The key's usage from ``first`` to ``last`` (UTC days, inclusive), one entry
        per day or per alias that had any, in order (by day, or by alias name)."""
        ...


class SqlUsageRepository:
    def __init__(self, sessions: async_sessionmaker[AsyncSession]) -> None:
        self._sessions = sessions

    async def key_in_tenant(self, tenant_id: uuid.UUID, prefix: str) -> uuid.UUID | None:
        statement = select(ApiKey.id).where(ApiKey.prefix == prefix, ApiKey.tenant_id == tenant_id)
        async with self._sessions() as session:
            return await session.scalar(statement)

    async def totals(
        self,
        tenant_id: uuid.UUID,
        key_id: uuid.UUID,
        first: date,
        last: date,
        group_by: GroupBy,
    ) -> list[UsageTotals]:
        daily = UsageDaily
        group = daily.day if group_by is GroupBy.DAY else daily.alias
        statement = (
            select(
                group,
                func.sum(daily.requests),
                func.sum(daily.errors),
                func.sum(daily.input_tokens),
                func.sum(daily.output_tokens),
                func.sum(daily.cached_input_tokens),
                func.sum(daily.cost_usd),
            )
            # Tenant and key first: the leading columns of the primary key it reads.
            .where(daily.tenant_id == tenant_id, daily.key_id == key_id)
            .where(daily.day >= first, daily.day <= last)
            .group_by(group)
            .order_by(group)
        )
        async with self._sessions() as session:
            rows: list[Any] = list((await session.execute(statement)).all())
        return [
            UsageTotals(
                group=row[0],
                requests=int(row[1]),
                errors=int(row[2]),
                input_tokens=int(row[3]),
                output_tokens=int(row[4]),
                cached_input_tokens=int(row[5]),
                cost_usd=Decimal(row[6]),
            )
            for row in rows
        ]
