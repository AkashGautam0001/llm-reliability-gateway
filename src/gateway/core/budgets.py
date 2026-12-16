"""Spending budgets: who a budget caps, over what period, and where each period starts.

A budget caps what one *scope* (a whole tenant, or one key) may spend in USD per
*period* (a UTC day or a UTC month). A request is subject to every budget that covers
it: its key's and its tenant's, daily and monthly, and must fit within all of them.

Periods are calendar periods in UTC, not rolling windows: a daily budget resets at
00:00 UTC, a monthly one at 00:00 UTC on the 1st. UTC because a tenant's "day" must be
the same on every gateway instance, whatever time zone its server is set to; and
calendar periods because that is how spend is reported and invoiced.
"""

import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from enum import StrEnum


class BudgetScope(StrEnum):
    TENANT = "tenant"  # every key of the tenant, together
    KEY = "key"  # one key


class BudgetPeriod(StrEnum):
    DAILY = "daily"
    MONTHLY = "monthly"


@dataclass(frozen=True, slots=True)
class Budget:
    """One cap: ``scope_id`` (the tenant's or the key's id) may spend ``limit_usd`` per
    ``period``."""

    scope: BudgetScope
    scope_id: uuid.UUID
    period: BudgetPeriod
    limit_usd: Decimal


def period_bounds(period: BudgetPeriod, now: datetime) -> tuple[datetime, datetime]:
    """The period containing ``now``: its start (inclusive) and end (exclusive), in UTC."""
    if now.tzinfo is None:
        msg = "now must be timezone-aware"
        raise ValueError(msg)
    now = now.astimezone(UTC)
    day = now.replace(hour=0, minute=0, second=0, microsecond=0)
    if period is BudgetPeriod.DAILY:
        return day, day + timedelta(days=1)
    start = day.replace(day=1)
    # The 1st of the next month: day 28 + 4 days is always in the next month.
    end = (start.replace(day=28) + timedelta(days=4)).replace(day=1)
    return start, end


def period_label(period: BudgetPeriod, now: datetime) -> str:
    """The period's name, e.g. ``2026-12-16`` (daily) or ``2026-12`` (monthly): part of
    the key its spend is counted under, so a new period starts from zero by itself."""
    start, _ = period_bounds(period, now)
    return start.strftime("%Y-%m-%d" if period is BudgetPeriod.DAILY else "%Y-%m")
