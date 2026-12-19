"""Spending budgets, enforced with reserve-then-settle accounting in Redis.

Checking "spent < cap" before a call and adding the cost after it is not enough: fifty
requests that arrive together all see the same "spent", all pass, and together spend
far past the cap. So, two phases:

1. **Reserve** before the call: the request's worst-case cost (its whole prompt at the
   input price, its ``max_tokens`` at the output price, at the dearest candidate it may
   be served by) is checked against ``cap - spent - reserved`` and added to
   ``reserved``, in one Lua script (``lua/budget_reserve.lua``). Concurrent requests
   then see each other's reservations: the cap can't be overcommitted.
2. **Settle** after it, however it ended: the estimate leaves ``reserved`` and the real
   cost joins ``spent`` (``lua/budget_settle.lua``). A failed call costs nothing.

The cap can be passed only by what a settled cost exceeds its estimate by: a prompt
the estimate undercounted, or a reply longer than the ``max_tokens`` assumed.

A request is subject to every budget that covers it (its key's and its tenant's, daily
and monthly), and it is reserved against all of them or none. Each counts in its own
pair of counters, ``bud:{scope}:{id}:{period}:spent`` and ``:reserved``, integers in
nano-dollars (the precision costs are rounded to): integer arithmetic in Redis is
exact, where floats would drift. The period is part of the key, so a new period starts
from zero by itself, and the old keys expire a grace period after it ends.

Each reservation also writes a record, ``res:{reservation id}``, that settling deletes,
and indexes it by when it counts as abandoned (its request's deadline plus a margin).
A request that never settles (its gateway crashed) leaves both behind, and the reaper
(``reaper.py``) releases its estimate once that time has passed.
"""

import asyncio
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import ROUND_CEILING, Decimal
from typing import Final

from redis.asyncio import Redis
from redis.exceptions import RedisError

from gateway.core.budgets import Budget, BudgetPeriod, BudgetScope, period_bounds, period_label
from gateway.core.errors import BudgetExceededError
from gateway.core.logging import get_logger
from gateway.cost import USD_QUANTUM, format_usd
from gateway.redis import LuaScript

BUDGET_RESERVE: Final = LuaScript.from_package("gateway.limits", "budget_reserve")
BUDGET_SETTLE: Final = LuaScript.from_package("gateway.limits", "budget_settle")

# How long a period's counters outlive it. Long enough for a request that reserved just
# before midnight to settle after it: it settles against the period it reserved in.
COUNTER_GRACE: Final = timedelta(days=1)

# Every unsettled reservation's record, scored by when it counts as abandoned (Unix ms,
# on Redis's clock): what the reaper scans.
RESERVATION_INDEX: Final = "bud:reservations"

log = get_logger("gateway.limits")


def to_nanos(usd: Decimal) -> int:
    """USD as whole nano-dollars, rounded up: an estimate is never rounded below itself."""
    return int((usd / USD_QUANTUM).to_integral_value(rounding=ROUND_CEILING))


def from_nanos(nanos: int) -> Decimal:
    return nanos * USD_QUANTUM


@dataclass(frozen=True, slots=True)
class BudgetCounters:
    """Where one budget's spend in one period is counted."""

    budget: Budget
    spent_key: str
    reserved_key: str
    expire_at_ms: int  # Unix time: the period's end plus the grace

    @classmethod
    def for_period(cls, budget: Budget, now: datetime) -> "BudgetCounters":
        """The counters of the period ``now`` falls in."""
        _, end = period_bounds(budget.period, now)
        prefix = f"bud:{budget.scope}:{budget.scope_id}:{period_label(budget.period, now)}"
        return cls(
            budget=budget,
            spent_key=f"{prefix}:spent",
            reserved_key=f"{prefix}:reserved",
            expire_at_ms=int((end + COUNTER_GRACE).timestamp() * 1000),
        )


def reservation_key(reservation_id: str) -> str:
    return f"res:{reservation_id}"


def describe(budget: Budget) -> str:
    """``the daily budget of this API key``, for messages a client reads."""
    period = "daily" if budget.period is BudgetPeriod.DAILY else "monthly"
    owner = "this API key" if budget.scope is BudgetScope.KEY else "this API key's tenant"
    return f"the {period} budget of {owner}"


class BudgetLedger:
    """Budget counters in Redis, shared by every gateway instance.

    Raises ``redis.exceptions.RedisError`` when Redis can't be reached; the caller
    decides what that means (for budgets: refuse, since unchecked spend can't be undone).
    """

    def __init__(self, client: Redis) -> None:
        self._client = client

    async def reserve(
        self,
        budgets: Sequence[Budget],
        estimate: Decimal,
        *,
        now: datetime,
        ttl_s: float,
        request_id: str,
    ) -> "BudgetReservation":
        """Reserve ``estimate`` against every budget in ``budgets``, or raise
        ``BudgetExceededError`` (and reserve nothing) if it doesn't fit in one of them.

        ``now`` picks each budget's period; ``ttl_s`` is how long until the reservation,
        if never settled, counts as abandoned and the reaper may release it.
        """
        if not budgets:
            msg = "reserve needs at least one budget"
            raise ValueError(msg)
        counters = [BudgetCounters.for_period(budget, now) for budget in budgets]
        estimate_nanos = to_nanos(estimate)
        # A fresh id, not the request id: that one may come from the client, and two
        # requests sending the same one must not share (and delete) one reservation.
        record = reservation_key(uuid.uuid4().hex)
        reply = await BUDGET_RESERVE(
            self._client,
            keys=[record, RESERVATION_INDEX, *_counter_keys(counters)],
            args=[
                estimate_nanos,
                max(1, int(ttl_s * 1000)),
                request_id,
                *(arg for c in counters for arg in (to_nanos(c.budget.limit_usd), c.expire_at_ms)),
            ],
        )
        match reply:
            case [1]:
                return BudgetReservation(self, record, counters, estimate_nanos)
            case [0, int(index), int(left_nanos)]:
                budget = counters[index - 1].budget
                raise BudgetExceededError(
                    f"Spending budget reached: {describe(budget)} "
                    f"(${format_usd(budget.limit_usd)}) has ${format_usd(from_nanos(left_nanos))}"
                    f" left, and this request may cost up to ${format_usd(estimate)}. "
                    "A lower max_tokens lowers that worst case.",
                    scope=budget.scope.value,
                )
            case _:  # pragma: no cover - only if the script and this code disagree
                msg = f"unexpected reply from {BUDGET_RESERVE!r}: {reply!r}"
                raise RuntimeError(msg)

    async def settle(
        self, record: str, counters: Sequence[BudgetCounters], estimate_nanos: int, actual: Decimal
    ) -> bool:
        """Release ``estimate_nanos`` from ``reserved`` (if the record still exists) and
        add ``actual`` to ``spent``. True if the reservation was released here."""
        reply = await BUDGET_SETTLE(
            self._client,
            keys=[record, RESERVATION_INDEX, *_counter_keys(counters)],
            args=[estimate_nanos, to_nanos(actual), *(c.expire_at_ms for c in counters)],
        )
        return reply == 1

    async def counters(self, counters: BudgetCounters) -> tuple[Decimal, Decimal]:
        """A budget's (spent, reserved) in its period, in USD. For tests and admin."""
        spent, reserved = await self._client.mget(counters.spent_key, counters.reserved_key)
        return from_nanos(int(spent or 0)), from_nanos(int(reserved or 0))


def _counter_keys(counters: Sequence[BudgetCounters]) -> list[str]:
    return [key for c in counters for key in (c.spent_key, c.reserved_key)]


# Settlements still running after the request that started them was cancelled, kept
# here so they aren't garbage-collected mid-flight (as in ``rate_limiter.py``).
_settling: set[asyncio.Task[bool | None]] = set()


class BudgetReservation:
    """A request's worst-case cost, held against its budgets until ``settle``."""

    def __init__(
        self,
        ledger: BudgetLedger,
        record: str,
        counters: Sequence[BudgetCounters],
        estimate_nanos: int,
    ) -> None:
        self.ledger = ledger
        self.record = record
        self.counters = tuple(counters)
        self.estimate_nanos = estimate_nanos
        self.settled = False

    @property
    def estimate(self) -> Decimal:
        return from_nanos(self.estimate_nanos)

    def __repr__(self) -> str:
        return f"BudgetReservation({self.record!r}, estimate={format_usd(self.estimate)})"

    async def settle(self, actual: Decimal) -> bool | None:
        """Charge ``actual`` USD in place of the estimate. Only the first call counts;
        ``Decimal(0)`` releases the reservation for a call that produced nothing.

        Returns whether the reservation was released here (False: a reaper got there
        first; the cost is still charged), or None for a second call or a Redis failure.

        Never raises for Redis: the request has been served, and failing it now would
        not unspend the money. An unsettled reservation holds budget only until the
        reaper releases it; the cost it didn't record is the one thing lost. Shielded,
        like the token settlement: a request cancelled meanwhile still settles.
        """
        if self.settled:
            return None
        self.settled = True
        task = asyncio.create_task(self._settle(actual))
        _settling.add(task)
        task.add_done_callback(_settling.discard)
        return await asyncio.shield(task)

    async def _settle(self, actual: Decimal) -> bool | None:
        try:
            return await self.ledger.settle(self.record, self.counters, self.estimate_nanos, actual)
        except RedisError as exc:
            log.warning(
                "budget_settle_failed",
                reservation=self.record,
                cost_usd=format_usd(actual),
                error_type=type(exc).__name__,
            )
            return None
