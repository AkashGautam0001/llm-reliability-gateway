"""Daily rollups: ``usage_daily`` summed from ``usage_events``, so reading usage over a
range never scans raw events.

A rollup *recomputes* whole days from the events and writes the totals with ``INSERT ...
ON CONFLICT DO UPDATE``, replacing the day's previous totals rather than adding to them:

* running it twice changes nothing, so a rollup cut short, or run by two workers, can't
  double-count;
* events written late (the usage worker can lag, or catch up after an outage) are
  counted on the next run, as long as their day is still within the lookback.

Days are UTC days: an event counts on the UTC date of ``created_at`` (when its request
arrived), whatever the database session's time zone. The range read is half-open,
``[midnight, next midnight)``, so an event at exactly midnight counts once, on the new day.

A request counts as an error when it got an error status, or when its error code is set
with a 200 (a stream that failed or was abandoned after it started).
"""

import asyncio
import contextlib
from collections.abc import Callable
from datetime import UTC, date, datetime, time, timedelta
from typing import Final

from sqlalchemy import Date, cast, func, or_, select, text
from sqlalchemy.dialects.postgresql import Insert, insert
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from gateway.core.logging import get_logger
from gateway.db import UsageDaily
from gateway.db import UsageEvent as UsageEventRow

log = get_logger("gateway.usage.rollup")

# The advisory lock only one rollup holds at a time ("usag" in ASCII). Concurrent upserts
# of the same rows would be correct but could deadlock, each holding rows the other wants.
ROLLUP_LOCK_ID: Final = 0x75736167

_SUMMED: Final = ("input_tokens", "output_tokens", "cached_input_tokens", "cost_usd")


def day_start(day: date) -> datetime:
    """Midnight UTC at the start of ``day``."""
    return datetime.combine(day, time(), tzinfo=UTC)


def rollup_statement(first: date, last: date) -> Insert:
    """The upsert that recomputes every day from ``first`` to ``last``, inclusive."""
    event = UsageEventRow
    # timezone('UTC', timestamptz) is the UTC wall-clock time; its date, the UTC day.
    day = cast(func.timezone("UTC", event.created_at), Date)
    is_error = or_(event.status >= 400, event.error_code.is_not(None))
    totals = (
        select(
            event.tenant_id,
            event.key_id,
            day,
            event.alias,
            func.count(),
            func.count().filter(is_error),
            *(func.coalesce(func.sum(getattr(event, name)), 0) for name in _SUMMED),
            func.now(),
        )
        .where(event.created_at >= day_start(first))
        .where(event.created_at < day_start(last + timedelta(days=1)))
        .group_by(event.tenant_id, event.key_id, day, event.alias)
    )
    columns = (
        "tenant_id",
        "key_id",
        "day",
        "alias",
        "requests",
        "errors",
        *_SUMMED,
        "updated_at",
    )
    upsert = insert(UsageDaily).from_select(columns, totals)
    replaced = ("requests", "errors", *_SUMMED, "updated_at")
    return upsert.on_conflict_do_update(
        index_elements=["tenant_id", "key_id", "day", "alias"],
        # The recomputed totals replace the old ones: never old + new.
        set_={name: upsert.excluded[name] for name in replaced},
    )


async def roll_up(session: AsyncSession, first: date, last: date) -> int | None:
    """Recompute the days from ``first`` to ``last`` (inclusive) in the current
    transaction. Returns the (tenant, key, day, alias) rows written, or None if another
    rollup holds the lock (it is doing the same work)."""
    locked = await session.scalar(
        text("SELECT pg_try_advisory_xact_lock(:id)"), {"id": ROLLUP_LOCK_ID}
    )
    if not locked:
        return None
    result = await session.execute(rollup_statement(first, last))
    return int(result.rowcount)  # type: ignore[attr-defined]


class UsageRollup:
    """Rolls up today and the ``lookback_days`` before it, every ``interval_s``."""

    def __init__(
        self,
        sessions: async_sessionmaker[AsyncSession],
        *,
        interval_s: float,
        lookback_days: int,
        today: Callable[[], date] = lambda: datetime.now(UTC).date(),
    ) -> None:
        self._sessions = sessions
        self.interval_s = interval_s
        self.lookback_days = lookback_days
        self._today = today
        self._stopping = asyncio.Event()

    async def run_once(self) -> int | None:
        """One rollup, in its own transaction (the lock is released with it)."""
        last = self._today()
        first = last - timedelta(days=self.lookback_days)
        async with self._sessions.begin() as session:
            rows = await roll_up(session, first, last)
        if rows is None:
            log.info("usage_rollup_skipped", reason="locked")
        else:
            log.info(
                "usage_rolled_up", first_day=first.isoformat(), last_day=last.isoformat(), rows=rows
            )
        return rows

    async def run(self) -> None:
        """Roll up at once, then every ``interval_s``, until ``stop``. A failed round
        (the database down) is logged, and the next one tried."""
        while not self._stopping.is_set():
            try:
                await self.run_once()
            except (SQLAlchemyError, OSError) as exc:
                log.warning("usage_rollup_failed", error_type=type(exc).__name__)
            except Exception:  # a bug: still no reason to stop rolling up for good
                log.exception("usage_rollup_failed")
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._stopping.wait(), self.interval_s)

    def stop(self) -> None:
        """Make ``run`` return after the rollup in progress, if any."""
        self._stopping.set()
