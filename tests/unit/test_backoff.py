"""Exponential backoff with full jitter: properties over every input Hypothesis can find,
plus the deadline rule, on a fake clock and a fake sleeper."""

import asyncio
import random
import statistics

import pytest
from hypothesis import given
from hypothesis import strategies as st

from gateway.core.deadline import Deadline
from gateway.resilience.backoff import Backoff
from tests.fakes import FakeClock

bases = st.floats(min_value=0.001, max_value=10, allow_nan=False)
extra = st.floats(min_value=0, max_value=100, allow_nan=False)  # cap_s - base_s
attempts = st.integers(min_value=0, max_value=10_000)
seeds = st.integers(min_value=0, max_value=2**32 - 1)
waits = st.floats(min_value=0, max_value=1_000, allow_nan=False)


def make(base_s: float, extra_s: float, seed: int = 0) -> Backoff:
    return Backoff(base_s=base_s, cap_s=base_s + extra_s, rng=random.Random(seed))


class FakeSleeper:
    """Records each sleep and moves the fake clock instead of waiting."""

    def __init__(self, clock: FakeClock) -> None:
        self.clock = clock
        self.slept: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.clock.advance(seconds)


# --- properties ---------------------------------------------------------------------------------


@given(bases, extra, attempts, seeds)
def test_delay_is_always_within_the_window(
    base_s: float, extra_s: float, attempt: int, seed: int
) -> None:
    backoff = make(base_s, extra_s, seed)
    ceiling = min(backoff.cap_s, base_s * 2.0 ** min(attempt, 64))
    assert backoff.ceiling(attempt) == ceiling
    assert 0 <= backoff.delay(attempt) <= ceiling <= backoff.cap_s


@given(bases, extra, attempts, seeds, waits)
def test_retry_after_is_a_floor_and_the_only_way_past_the_cap(
    base_s: float, extra_s: float, attempt: int, seed: int, retry_after_s: float
) -> None:
    backoff = make(base_s, extra_s, seed)
    delay = backoff.delay(attempt, retry_after_s=retry_after_s)
    assert retry_after_s <= delay <= max(backoff.ceiling(attempt), retry_after_s)


@given(bases, extra, st.integers(min_value=0, max_value=200))
def test_the_window_grows_until_it_reaches_the_cap(
    base_s: float, extra_s: float, attempt: int
) -> None:
    backoff = make(base_s, extra_s)
    now, after = backoff.ceiling(attempt), backoff.ceiling(attempt + 1)
    assert now <= after <= backoff.cap_s
    if after < backoff.cap_s:
        assert after == pytest.approx(2 * now)  # doubling, while under the cap


@given(bases, extra, attempts, seeds, waits, st.floats(min_value=0, max_value=60))
def test_wait_sleeps_only_when_the_retry_still_fits_the_deadline(
    base_s: float,
    extra_s: float,
    attempt: int,
    seed: int,
    retry_after_s: float,
    budget_s: float,
) -> None:
    clock = FakeClock()
    sleeper = FakeSleeper(clock)
    backoff = Backoff(base_s=base_s, cap_s=base_s + extra_s, rng=random.Random(seed), sleep=sleeper)
    deadline = Deadline.after(budget_s, clock=clock)
    expected = make(base_s, extra_s, seed).delay(attempt, retry_after_s=retry_after_s)

    waited = asyncio.run(backoff.wait(attempt, deadline=deadline, retry_after_s=retry_after_s))

    if waited:
        assert sleeper.slept == [expected]
        assert not deadline.expired  # time is left for the retry itself
    else:
        assert sleeper.slept == []
        # Sleeping would have ended at or past the deadline. Stated on the clock's scale,
        # as the code compares: in plain durations float rounding can disagree.
        assert clock.monotonic() + expected >= deadline.expires_at


# --- examples ---------------------------------------------------------------------------------


def test_the_configured_defaults() -> None:
    backoff = Backoff(base_s=0.2, cap_s=3.0)
    assert [backoff.ceiling(a) for a in range(6)] == [0.2, 0.4, 0.8, 1.6, 3.0, 3.0]


def test_a_huge_attempt_number_does_not_overflow() -> None:
    assert Backoff(base_s=0.2, cap_s=3.0).ceiling(10**9) == 3.0


def test_full_jitter_spreads_retries_over_the_whole_window() -> None:
    """Why jitter works: 1000 clients failing at the same instant don't retry together."""
    backoff = Backoff(base_s=1.0, cap_s=1.0, rng=random.Random(42))
    delays = [backoff.delay(0) for _ in range(1000)]
    assert statistics.mean(delays) == pytest.approx(0.5, abs=0.05)  # uniform on [0, 1]
    # Every tenth of the window gets its share: a trickle, not a wave.
    buckets = [sum(1 for d in delays if i / 10 <= d < (i + 1) / 10) for i in range(10)]
    assert min(buckets) > 60


def test_the_same_seed_gives_the_same_delays() -> None:
    first = Backoff(base_s=0.2, cap_s=3.0, rng=random.Random(7))
    second = Backoff(base_s=0.2, cap_s=3.0, rng=random.Random(7))
    assert [first.delay(a) for a in range(10)] == [second.delay(a) for a in range(10)]


async def test_wait_uses_the_real_sleep_by_default() -> None:
    backoff = Backoff(base_s=0.01, cap_s=0.01)
    loop = asyncio.get_running_loop()
    start = loop.time()
    assert await backoff.wait(0, deadline=Deadline.after(10), retry_after_s=0.05)
    assert loop.time() - start >= 0.05 - 0.02  # the Windows timer tick: see python-concepts


async def test_a_wait_reaching_exactly_the_deadline_is_refused() -> None:
    clock = FakeClock()
    sleeper = FakeSleeper(clock)
    backoff = Backoff(base_s=1, cap_s=1, sleep=sleeper)
    waited = await backoff.wait(0, deadline=Deadline.after(2, clock=clock), retry_after_s=2)
    assert not waited
    assert sleeper.slept == []


@pytest.mark.parametrize(("base_s", "cap_s"), [(0, 1), (-1, 1), (2, 1)])
def test_bad_parameters_are_refused(base_s: float, cap_s: float) -> None:
    with pytest.raises(ValueError, match="base_s"):
        Backoff(base_s=base_s, cap_s=cap_s)


def test_a_negative_attempt_is_a_bug() -> None:
    with pytest.raises(ValueError, match="attempt"):
        Backoff(base_s=0.2, cap_s=3.0).ceiling(-1)
