"""``GET /v1/usage``: what a key has used and spent, per day or per model.

Read from the daily rollup, which the usage worker updates every minute or so: a
request shows up here within a couple of minutes, not at once. Its exact cost is in its
own response (``X-Cost-USD``) straight away.

Every key may read its own usage. An admin key may also read any key of its own
tenant's, by prefix (``?key=``). A prefix from another tenant gets the same 404 as one
that doesn't exist: a key learns nothing about other tenants, not even that the key exists.
"""

import uuid
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from typing import Annotated, Final

from fastapi import APIRouter, Depends, Query, Request
from sqlalchemy.exc import SQLAlchemyError

from gateway.api.dependencies import PrincipalDep
from gateway.auth.principal import Principal
from gateway.core.errors import (
    InvalidRequestError,
    NotFoundError,
    PermissionDeniedError,
    UsageUnavailableError,
)
from gateway.core.logging import get_logger
from gateway.schemas.usage import UsageEntry, UsageQuery, UsageReport, UsageTotals
from gateway.usage.repository import GroupBy, UsageRepository
from gateway.usage.repository import UsageTotals as UsageRow

router = APIRouter(tags=["usage"])
log = get_logger("gateway.usage")

DEFAULT_DAYS: Final = 30
MAX_DAYS: Final = 366


async def get_usage_repository(request: Request) -> UsageRepository:
    """The app's usage repository. Tests swap it for one in memory."""
    repository: UsageRepository = request.app.state.usage_repository
    return repository


UsageRepositoryDep = Annotated[UsageRepository, Depends(get_usage_repository)]


def today_utc() -> date:
    return datetime.now(UTC).date()


TodayDep = Annotated[date, Depends(today_utc)]


@router.get("/v1/usage")
async def get_usage(
    query: Annotated[UsageQuery, Query()],
    principal: PrincipalDep,
    repository: UsageRepositoryDep,
    today: TodayDep,
) -> UsageReport:
    """The calling key's usage (or, for an admin key, another key of its tenant's) over
    a range of UTC days, per day or per model alias, with the range's total."""
    last = query.to or today
    first = query.from_ or last - timedelta(days=DEFAULT_DAYS - 1)
    if first > last:
        raise InvalidRequestError("`from` must not be after `to`.")
    if (last - first).days + 1 > MAX_DAYS:
        raise InvalidRequestError(f"The range may cover at most {MAX_DAYS} days.")
    try:
        key_id, prefix = await _whose(query.key, principal, repository)
        found = await repository.totals(principal.tenant_id, key_id, first, last, query.group_by)
    except (SQLAlchemyError, OSError) as exc:
        log.warning("usage_read_failed", error_type=type(exc).__name__)
        raise UsageUnavailableError from None
    entries = [_entry(totals, query.group_by) for totals in found]
    return UsageReport(
        key=prefix,
        from_=first,
        to=last,
        group_by=query.group_by,
        data=entries,
        total=_sum(entries),
    )


async def _whose(
    prefix: str | None, principal: Principal, repository: UsageRepository
) -> tuple[uuid.UUID, str]:
    """The key to report on: the caller's own, or (admins only) one of its tenant's."""
    if prefix is None or prefix == principal.key_prefix:
        return principal.key_id, principal.key_prefix
    if not principal.scopes.admin:
        raise PermissionDeniedError("Only an admin API key may read another key's usage.")
    key_id = await repository.key_in_tenant(principal.tenant_id, prefix)
    if key_id is None:
        raise NotFoundError(f"There is no API key {prefix!r} in your tenant.")
    return key_id, prefix


def _entry(row: UsageRow, group_by: GroupBy) -> UsageEntry:
    day = row.group if group_by is GroupBy.DAY else None
    model = row.group if group_by is GroupBy.MODEL else None
    return UsageEntry(
        day=day if isinstance(day, date) else None,
        model=model if isinstance(model, str) else None,
        requests=row.requests,
        errors=row.errors,
        input_tokens=row.input_tokens,
        output_tokens=row.output_tokens,
        cached_input_tokens=row.cached_input_tokens,
        cost_usd=row.cost_usd,
    )


def _sum(entries: list[UsageEntry]) -> UsageTotals:
    return UsageTotals(
        requests=sum(e.requests for e in entries),
        errors=sum(e.errors for e in entries),
        input_tokens=sum(e.input_tokens for e in entries),
        output_tokens=sum(e.output_tokens for e in entries),
        cached_input_tokens=sum(e.cached_input_tokens for e in entries),
        cost_usd=sum((e.cost_usd for e in entries), Decimal(0)),
    )
