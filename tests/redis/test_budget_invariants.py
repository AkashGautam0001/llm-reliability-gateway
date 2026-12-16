"""Budgets never overshoot, under any arrival pattern (Hypothesis, real Redis).

The claim: at every moment, for every budget,

    spent + reserved <= cap + tolerance,  tolerance = sum of overruns

where a request's overrun is what its real cost exceeded its reserved estimate by
(``max(0, actual - estimate)``). Reservation is what makes this hold: a request is
admitted only if its estimate fits beside everything spent *and* everything still
reserved by requests in flight, so in-flight requests can't jointly commit more than
the cap. Settling can only lower ``spent + reserved``, unless the cost exceeded the
estimate: that excess is the only way past the cap, and once past it nothing more is
admitted until the period ends.

In the gateway the estimate is a worst case (the whole prompt and ``max_tokens``, at
the dearest candidate), so an overrun needs the tokenizer to undercount the prompt
(another provider's tokenizer, or the character heuristic) or a provider to exceed
``max_tokens``. With estimates that hold, the tolerance is zero: the cap is exact.

Hypothesis generates the load: waves of concurrent requests over one to three Redis
clients (separate gateway instances), each subject to one to three budgets with random
caps, with random estimates near the caps, random real costs, random time in flight,
and some requests that crash after reserving (never settle) while a reaper runs. An
observer reads every counter in one ``MGET`` (an atomic snapshot) as fast as it can,
throughout. Afterwards:

* no snapshot broke the invariant;
* nothing is left reserved (crashed reservations reaped), and ``spent`` is exactly the
  sum of the settled requests' costs, to the nano-dollar;
* and the budget isn't trivially safe: requests are admitted.

Then the test is tested: a ledger that checks in one call and reserves in the next
must break the invariant, or the invariant would prove nothing.
"""

import asyncio
import os
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal

import pytest
from hypothesis import event, given, settings
from hypothesis import strategies as st
from redis.asyncio import Redis

from gateway.core.budgets import Budget, BudgetPeriod, BudgetScope
from gateway.core.errors import BudgetExceededError
from gateway.limits.budget import (
    BUDGET_RESERVE,
    RESERVATION_INDEX,
    BudgetCounters,
    BudgetLedger,
    BudgetReservation,
    from_nanos,
    reservation_key,
    to_nanos,
)
from gateway.limits.reaper import BudgetReaper
from gateway.redis import create_redis_client
from gateway.settings import RedisSettings

UNIT = 1_000_000  # nano-dollars in a tenth of a cent: caps and estimates are a few of these
CRASH_TTL_S = 0.02  # a crashed request's reservation is abandoned after this
LIVE_TTL_S = 60.0  # a live one's never is, during a test


@dataclass(frozen=True)
class Call:
    estimate: int  # nano-dollars reserved
    actual: int  # nano-dollars it really cost
    in_flight_s: float  # between reserving and settling
    crashes: bool  # reserves, then never settles

    @property
    def overrun(self) -> int:
        return max(0, self.actual - self.estimate)


@dataclass(frozen=True)
class Wave:
    pause_s: float  # before the wave
    calls: tuple[Call, ...]  # all sent at once


@dataclass(frozen=True)
class Pattern:
    caps: tuple[int, ...]  # one budget per cap, in nano-dollars
    instances: int
    waves: tuple[Wave, ...]


def calls(*, overruns: bool) -> st.SearchStrategy[Call]:
    @st.composite
    def call(draw: st.DrawFn) -> Call:
        estimate = draw(st.integers(min_value=UNIT, max_value=10 * UNIT))
        # Honest: anything up to the estimate. Overruns: up to half as much again.
        most = estimate * 3 // 2 if overruns else estimate
        return Call(
            estimate=estimate,
            actual=draw(st.integers(min_value=0, max_value=most)),
            in_flight_s=draw(st.sampled_from([0.0, 0.001, 0.005, 0.02])),
            crashes=draw(st.integers(min_value=0, max_value=9)) == 0,  # one in ten
        )

    return call()


@st.composite
def patterns(draw: st.DrawFn, *, overruns: bool = False) -> Pattern:
    wave = st.builds(
        Wave,
        pause_s=st.sampled_from([0.0, 0.005, 0.03]),
        calls=st.lists(calls(overruns=overruns), min_size=5, max_size=40).map(tuple),
    )
    return Pattern(
        # At least the largest estimate: the first request always fits on its own.
        caps=tuple(draw(st.lists(st.integers(10 * UNIT, 40 * UNIT), min_size=1, max_size=3))),
        instances=draw(st.integers(min_value=1, max_value=3)),
        waves=tuple(draw(st.lists(wave, min_size=1, max_size=5))),
    )


@pytest.fixture(scope="module")
def patient(redis_settings: RedisSettings) -> RedisSettings:
    """Generous timeouts: these tests are about atomicity, not latency."""
    return redis_settings.model_copy(update={"socket_timeout_s": 10.0, "pool_timeout_s": 10.0})


@dataclass
class Run:
    """What one pattern did, for the checks afterwards."""

    admitted: list[Call] = field(default_factory=list)
    refused: int = 0
    # Per budget, the largest spent + reserved any snapshot saw.
    peak: list[int] = field(default_factory=list)
    snapshots: int = 0


async def check_pattern(
    pattern: Pattern,
    redis_settings: RedisSettings,
    make_ledger: Callable[[Redis], BudgetLedger] = BudgetLedger,
) -> Run:
    """Run ``pattern`` against fresh budgets; assert the invariant held throughout."""
    clients = [create_redis_client(redis_settings) for _ in range(pattern.instances)]
    now = datetime.now(UTC)
    budgets = [
        Budget(
            scope=BudgetScope.KEY,
            scope_id=uuid.uuid4(),
            period=BudgetPeriod.DAILY,
            limit_usd=from_nanos(cap),
        )
        for cap in pattern.caps
    ]
    counters = [BudgetCounters.for_period(b, now) for b in budgets]
    keys = [key for c in counters for key in (c.spent_key, c.reserved_key)]
    run = Run(peak=[0] * len(budgets))
    reaper = BudgetReaper(clients[0], interval_s=0.01, batch=100)
    try:
        ledgers = [make_ledger(client) for client in clients]
        done = asyncio.Event()

        async def observe() -> None:
            while not done.is_set():
                values = await clients[-1].mget(keys)
                totals = [
                    int(values[i] or 0) + int(values[i + 1] or 0) for i in range(0, len(values), 2)
                ]
                run.peak = [max(p, t) for p, t in zip(run.peak, totals, strict=True)]
                run.snapshots += 1

        async def request(ledger: BudgetLedger, call: Call) -> None:
            try:
                reservation = await ledger.reserve(
                    budgets,
                    from_nanos(call.estimate),
                    now=now,
                    ttl_s=CRASH_TTL_S if call.crashes else LIVE_TTL_S,
                    request_id="invariant",
                )
            except BudgetExceededError:
                run.refused += 1
                return
            run.admitted.append(call)
            await asyncio.sleep(call.in_flight_s)
            if not call.crashes:
                await reservation.settle(from_nanos(call.actual))

        observer = asyncio.create_task(observe())
        reaping = asyncio.create_task(reaper.run())
        number = 0
        for wave in pattern.waves:
            await asyncio.sleep(wave.pause_s)
            await asyncio.gather(
                *(
                    request(ledgers[(number + i) % len(ledgers)], c)
                    for i, c in enumerate(wave.calls)
                )
            )
            number += len(wave.calls)
        done.set()
        await observer
        reaper.stop()
        await reaping

        # 1. No snapshot overshot any budget by more than the overruns allow.
        tolerance = sum(call.overrun for call in run.admitted)
        for cap, peak in zip(pattern.caps, run.peak, strict=True):
            assert peak <= cap + tolerance, (
                f"overshot: spent + reserved reached {peak} nano-USD, cap {cap} + "
                f"tolerance {tolerance} (admitted {len(run.admitted)}, refused {run.refused}, "
                f"{run.snapshots} snapshots)"
            )
        # 2. Everything reconciles: crashed reservations reaped, spend exact.
        await asyncio.sleep(CRASH_TTL_S)
        assert await reaper.reap_once() is not None
        settled = sum(call.actual for call in run.admitted if not call.crashes)
        for c in counters:
            spent, reserved = await BudgetLedger(clients[0]).counters(c)
            assert reserved == 0
            assert spent == from_nanos(settled)
        # 3. Not trivially safe: every cap fits the largest estimate, so the first
        # reservation Redis runs is always admitted.
        assert run.admitted, "an empty budget refused everything"
        return run
    finally:
        await clients[0].delete(*keys)
        for client in clients:
            await client.aclose()


def describe_load(pattern: Pattern, run: Run) -> None:
    """What the load reached, for ``--hypothesis-show-statistics``: patterns that never
    come near a cap would prove little."""
    event("some requests refused at a cap" if run.refused else "none refused")
    if any(peak > cap for cap, peak in zip(pattern.caps, run.peak, strict=True)):
        event("past a cap, within the overruns' tolerance")


# Each example is one random pattern of up to 5 waves of 5 to 40 concurrent requests, a
# wave typically reserving more than a whole cap.
# CI (GitHub Actions sets CI=true) runs more of them; a local run stays quick.
EXAMPLES = 150 if os.environ.get("CI") else 40


@settings(max_examples=EXAMPLES, deadline=None)
@given(pattern=patterns())
def test_with_honest_estimates_the_cap_is_never_exceeded(
    patient: RedisSettings, pattern: Pattern
) -> None:
    # Tolerance 0 here: every cost is within its estimate.
    assert all(call.overrun == 0 for wave in pattern.waves for call in wave.calls)
    describe_load(pattern, asyncio.run(check_pattern(pattern, patient)))


@settings(max_examples=EXAMPLES, deadline=None)
@given(pattern=patterns(overruns=True))
def test_overruns_are_the_only_way_past_the_cap(patient: RedisSettings, pattern: Pattern) -> None:
    describe_load(pattern, asyncio.run(check_pattern(pattern, patient)))


def test_a_burst_across_instances_fills_the_budget_exactly(patient: RedisSettings) -> None:
    """Four instances, 200 requests at once, each costing a twentieth of the cap: exactly
    twenty fit, whatever order they arrive in."""
    burst = Pattern(
        caps=(20 * UNIT,),
        instances=4,
        waves=(Wave(0.0, (Call(UNIT, UNIT, 0.01, crashes=False),) * 200),),
    )
    run = asyncio.run(check_pattern(burst, patient))

    assert (len(run.admitted), run.refused) == (20, 180)
    assert run.peak == [20 * UNIT]  # filled exactly, and no further


def test_the_tolerance_is_tight_and_closes_the_budget(patient: RedisSettings) -> None:
    """Ten requests reserve the whole cap together, then each costs twice its estimate:
    the budget ends at exactly cap + the overruns. Past the cap, nothing more fits."""
    pattern = Pattern(
        caps=(10 * UNIT,),
        instances=2,
        waves=(
            # Long in flight: every reservation lands before the first settles.
            Wave(0.0, (Call(UNIT, 2 * UNIT, 0.3, crashes=False),) * 10),
            Wave(0.0, (Call(UNIT, UNIT, 0.0, crashes=False),) * 10),  # the budget is gone
        ),
    )
    run = asyncio.run(check_pattern(pattern, patient))

    assert len(run.admitted) == 10
    assert run.refused == 10
    assert run.peak == [20 * UNIT]  # cap 10 + overruns 10


# --- the invariant can fail --------------------------------------------------------------------


class CheckThenReserveLedger(BudgetLedger):
    """The bug the Lua script exists to prevent: read the counters, decide in Python,
    then reserve. Correct one request at a time; under concurrency, every request that
    reads before the first reservation lands sees the same room left."""

    def __init__(self, client: Redis) -> None:
        super().__init__(client)
        self._redis = client

    async def reserve(
        self,
        budgets: Sequence[Budget],
        estimate: Decimal,
        *,
        now: datetime,
        ttl_s: float,
        request_id: str,
    ) -> BudgetReservation:
        counters = [BudgetCounters.for_period(b, now) for b in budgets]
        for c in counters:
            spent, reserved = await self._redis.mget(c.spent_key, c.reserved_key)
            left = to_nanos(c.budget.limit_usd) - int(spent or 0) - int(reserved or 0)
            if to_nanos(estimate) > left:
                raise BudgetExceededError
        # The real script, with caps it can never hit: the check above is the only one.
        record = reservation_key(uuid.uuid4().hex)
        keys = [key for c in counters for key in (c.spent_key, c.reserved_key)]
        unlimited = 10**15
        await BUDGET_RESERVE(
            self._redis,
            keys=[record, RESERVATION_INDEX, *keys],
            args=[
                to_nanos(estimate),
                int(ttl_s * 1000),
                request_id,
                *(arg for c in counters for arg in (unlimited, c.expire_at_ms)),
            ],
        )
        return BudgetReservation(self, record, counters, to_nanos(estimate))


BURST = Pattern(
    caps=(20 * UNIT,),
    instances=2,
    waves=(Wave(0.0, (Call(UNIT, UNIT, 0.01, crashes=False),) * 100),),
)


def test_the_invariant_catches_a_check_then_reserve_ledger(patient: RedisSettings) -> None:
    with pytest.raises(AssertionError, match="overshot"):
        asyncio.run(check_pattern(BURST, patient, CheckThenReserveLedger))


def test_the_same_burst_is_safe_with_the_real_ledger(patient: RedisSettings) -> None:
    asyncio.run(check_pattern(BURST, patient))
