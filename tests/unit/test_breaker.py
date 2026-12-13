"""The circuit breaker's state machine, one transition at a time, on a fake clock."""

import pytest

from gateway.domain import ErrorCategory, ProviderError
from gateway.resilience.breaker import (
    BreakerState,
    CircuitBreaker,
    Permit,
    counts_as_failure,
)
from gateway.routing.config import BreakerConfig
from tests.fakes import FakeClock

CLOSED, OPEN, HALF_OPEN = BreakerState.CLOSED, BreakerState.OPEN, BreakerState.HALF_OPEN
CONFIG = BreakerConfig(window=10, min_calls=4, failure_rate=0.5, cooldown_s=20, half_open_probes=2)


def make(config: BreakerConfig = CONFIG) -> tuple[CircuitBreaker, FakeClock, list[tuple[str, str]]]:
    clock = FakeClock()
    changes: list[tuple[str, str]] = []
    breaker = CircuitBreaker(
        config, clock=clock, on_change=lambda old, new: changes.append((old.value, new.value))
    )
    return breaker, clock, changes


def permit(breaker: CircuitBreaker) -> Permit:
    granted = breaker.try_acquire()
    assert granted is not None, f"refused in state {breaker.state}"
    return granted


def succeed(breaker: CircuitBreaker, times: int = 1) -> None:
    for _ in range(times):
        breaker.record_success(permit(breaker))


def fail(breaker: CircuitBreaker, times: int = 1) -> None:
    for _ in range(times):
        breaker.record_failure(permit(breaker))


def opened() -> tuple[CircuitBreaker, FakeClock, list[tuple[str, str]]]:
    breaker, clock, changes = make()
    fail(breaker, 4)
    assert breaker.state is OPEN
    return breaker, clock, changes


def half_opened() -> tuple[CircuitBreaker, FakeClock, list[tuple[str, str]]]:
    breaker, clock, changes = opened()
    clock.advance(20)
    assert breaker.state is HALF_OPEN
    return breaker, clock, changes


# --- closed -------------------------------------------------------------------------------------


def test_starts_closed_and_lets_calls_through() -> None:
    breaker, _, changes = make()
    assert breaker.state is CLOSED
    granted = permit(breaker)
    assert granted.probe is False
    assert changes == []


def test_stays_closed_below_min_calls_even_if_all_fail() -> None:
    breaker, _, _ = make()
    fail(breaker, 3)  # min_calls is 4
    assert breaker.state is CLOSED
    assert breaker.failure_rate() == 1.0


def test_opens_once_min_calls_are_in_and_the_rate_is_over_the_threshold() -> None:
    breaker, _, changes = make()
    succeed(breaker, 1)
    fail(breaker, 3)  # 3 of 4 = 75% > 50%
    assert breaker.state is OPEN
    assert changes == [("closed", "open")]


def test_exactly_at_the_threshold_stays_closed() -> None:
    breaker, _, _ = make()
    succeed(breaker, 2)
    fail(breaker, 2)  # 50%, not above it
    assert breaker.state is CLOSED
    assert breaker.failure_rate() == 0.5


def test_the_window_slides_old_failures_out() -> None:
    breaker, _, _ = make(BreakerConfig(window=4, min_calls=4, failure_rate=0.5))
    succeed(breaker, 2)
    fail(breaker, 2)  # [ok ok F F] = 50%
    succeed(breaker, 2)  # [F F ok ok]: the first two oks slid out
    assert breaker.failure_rate() == 0.5
    succeed(breaker, 2)  # [ok ok ok ok]: the failures slid out too
    assert breaker.failure_rate() == 0.0
    assert breaker.state is CLOSED


def test_mostly_healthy_traffic_never_opens() -> None:
    breaker, _, _ = make()
    for _ in range(50):
        succeed(breaker, 3)
        fail(breaker, 1)  # 25% failures, steadily
    assert breaker.state is CLOSED


def test_ignored_outcomes_are_not_in_the_window() -> None:
    breaker, _, _ = make()
    for _ in range(10):
        breaker.record_ignored(permit(breaker))  # a stream of 429s
    assert breaker.failure_rate() == 0.0
    fail(breaker, 3)
    assert breaker.state is CLOSED  # still only 3 calls counted


def test_an_empty_window_has_no_failure_rate() -> None:
    breaker, _, _ = make()
    assert breaker.failure_rate() == 0.0


# --- open ---------------------------------------------------------------------------------------


def test_open_refuses_calls() -> None:
    breaker, _, _ = opened()
    assert breaker.try_acquire() is None
    assert breaker.try_acquire() is None


def test_open_until_the_cooldown_has_passed() -> None:
    breaker, clock, _ = opened()
    clock.advance(19.999)
    assert breaker.state is OPEN
    assert breaker.try_acquire() is None


def test_the_cooldown_ends_by_itself() -> None:
    breaker, clock, changes = opened()
    clock.advance(20)
    assert breaker.state is HALF_OPEN  # no call was needed to notice
    assert changes == [("closed", "open"), ("open", "half_open")]


def test_opening_clears_the_window() -> None:
    breaker, _, _ = opened()
    assert breaker.failure_rate() == 0.0


# --- half-open ----------------------------------------------------------------------------------


def test_half_open_allows_only_the_configured_number_of_probes() -> None:
    breaker, _, _ = half_opened()
    first, second = permit(breaker), permit(breaker)
    assert first.probe and second.probe
    assert breaker.try_acquire() is None  # both probe slots in flight


def test_probes_must_all_succeed_to_close() -> None:
    breaker, _, changes = half_opened()
    first, second = permit(breaker), permit(breaker)
    breaker.record_success(first)
    assert breaker.state is HALF_OPEN  # one of two
    breaker.record_success(second)
    assert breaker.state is CLOSED
    assert changes[-1] == ("half_open", "closed")


def test_closing_starts_with_a_clean_window() -> None:
    breaker, _, _ = half_opened()
    succeed(breaker, 2)
    assert breaker.state is CLOSED
    assert breaker.failure_rate() == 0.0
    fail(breaker, 3)  # the old failures don't count against it
    assert breaker.state is CLOSED


def test_a_failed_probe_reopens_with_a_fresh_cooldown() -> None:
    breaker, clock, changes = half_opened()
    first, second = permit(breaker), permit(breaker)
    breaker.record_failure(first)
    assert breaker.state is OPEN
    assert changes[-1] == ("half_open", "open")
    clock.advance(19)
    assert breaker.state is OPEN  # the cooldown restarted at the failure
    clock.advance(1)
    assert breaker.state is HALF_OPEN
    breaker.record_success(second)  # from the earlier half-open: stale, ignored
    assert breaker.state is HALF_OPEN
    # ...and it didn't free a slot it no longer holds: still exactly two probes.
    assert permit(breaker).probe and permit(breaker).probe
    assert breaker.try_acquire() is None


def test_a_successful_probe_frees_its_slot() -> None:
    breaker, _, _ = half_opened()
    first, second = permit(breaker), permit(breaker)
    breaker.record_success(first)
    third = breaker.try_acquire()  # first's slot is free again
    assert third is not None
    assert breaker.try_acquire() is None
    breaker.record_success(second)
    assert breaker.state is CLOSED


def test_an_ignored_probe_frees_its_slot_and_decides_nothing() -> None:
    breaker, _, _ = half_opened()
    first, _ = permit(breaker), permit(breaker)
    breaker.record_ignored(first)  # a 429 from a probe
    assert breaker.state is HALF_OPEN
    assert breaker.try_acquire() is not None


def test_one_probe_configured() -> None:
    breaker, clock, _ = make(BreakerConfig(window=4, min_calls=1, cooldown_s=5, half_open_probes=1))
    fail(breaker, 1)
    clock.advance(5)
    probe = permit(breaker)
    assert breaker.try_acquire() is None
    breaker.record_success(probe)
    assert breaker.state is CLOSED


# --- stale permits ------------------------------------------------------------------------------


def test_a_call_from_before_opening_cannot_close_it() -> None:
    breaker, _, _ = make()
    slow = permit(breaker)  # starts while closed...
    fail(breaker, 4)  # ...the breaker opens meanwhile...
    breaker.record_success(slow)  # ...and then the slow call succeeds
    assert breaker.state is OPEN
    assert breaker.failure_rate() == 0.0  # nor did it slip into the (cleared) window


def test_a_call_from_before_half_open_is_not_a_probe() -> None:
    breaker, clock, _ = make()
    slow = permit(breaker)
    fail(breaker, 4)
    clock.advance(20)
    assert breaker.state is HALF_OPEN
    breaker.record_failure(slow)  # a failure from the old closed period
    assert breaker.state is HALF_OPEN  # not counted as a failed probe
    assert breaker.failure_rate() == 0.0
    assert breaker.try_acquire() is not None


def test_a_failure_from_before_closing_does_not_count() -> None:
    breaker, _, _ = half_opened()
    probes = [permit(breaker), permit(breaker)]
    for probe in probes:
        breaker.record_success(probe)
    assert breaker.state is CLOSED
    stale = Permit(generation=0, probe=False)  # issued long ago
    breaker.record_failure(stale)
    assert breaker.failure_rate() == 0.0


def test_a_permit_is_settled_once() -> None:
    breaker, _, _ = make()
    granted = permit(breaker)
    breaker.record_success(granted)
    with pytest.raises(RuntimeError, match="already recorded"):
        breaker.record_failure(granted)


# --- from provider errors ------------------------------------------------------------------------


def error(category: ErrorCategory, status: int | None = None) -> ProviderError:
    return ProviderError(category, "x", provider="p", status=status)


@pytest.mark.parametrize(
    ("category", "expected"),
    [
        (ErrorCategory.TIMEOUT, True),
        (ErrorCategory.CONNECTION, True),
        (ErrorCategory.SERVER, True),
        (ErrorCategory.MALFORMED, True),
        (ErrorCategory.BAD_REQUEST, False),
        (ErrorCategory.CONTENT_POLICY, False),
        (ErrorCategory.RATE_LIMITED, None),
        (ErrorCategory.AUTH, None),
    ],
)
def test_what_counts_as_a_failure(category: ErrorCategory, expected: bool | None) -> None:
    assert counts_as_failure(error(category)) is expected


def test_every_category_has_a_verdict() -> None:
    for category in ErrorCategory:
        assert counts_as_failure(error(category)) in (True, False, None)


def test_record_maps_errors_to_outcomes() -> None:
    breaker, _, _ = make()
    breaker.record(permit(breaker))  # success
    breaker.record(permit(breaker), error(ErrorCategory.BAD_REQUEST, 400))  # success
    for _ in range(5):
        breaker.record(permit(breaker), error(ErrorCategory.RATE_LIMITED, 429))  # ignored
    assert breaker.failure_rate() == 0.0
    breaker.record(permit(breaker), error(ErrorCategory.SERVER, 500))
    breaker.record(permit(breaker), error(ErrorCategory.TIMEOUT))
    breaker.record(permit(breaker), error(ErrorCategory.CONNECTION))
    assert breaker.state is OPEN  # 3 of 5 counted calls failed


def test_429s_alone_never_open_it() -> None:
    breaker, _, _ = make()
    for _ in range(100):
        breaker.record(permit(breaker), error(ErrorCategory.RATE_LIMITED, 429))
    assert breaker.state is CLOSED


def test_works_without_a_listener() -> None:
    breaker = CircuitBreaker(CONFIG, clock=FakeClock())
    fail(breaker, 4)
    assert breaker.state is OPEN


def test_a_success_that_completes_min_calls_can_open_it() -> None:
    """Found by the stateful property test: the window was only judged on failures, so
    this breaker sat closed at 20% failures over a 10% threshold."""
    breaker, _, _ = make(BreakerConfig(window=5, min_calls=5, failure_rate=0.1))
    succeed(breaker, 3)
    fail(breaker, 1)  # 4 calls: below min_calls, so nothing to judge yet
    assert breaker.state is CLOSED
    succeed(breaker, 1)  # the 5th call: 1 of 5 failed = 20% > 10%
    assert breaker.state is OPEN


def test_cooldown_left_counts_down_while_open() -> None:
    breaker, clock, _ = opened()
    assert breaker.cooldown_left_s() == 20
    clock.advance(15)
    assert breaker.cooldown_left_s() == 5
    clock.advance(5)
    assert breaker.cooldown_left_s() == 0  # half-open now
    assert breaker.state is HALF_OPEN


def test_cooldown_left_is_zero_when_closed() -> None:
    breaker, _, _ = make()
    assert breaker.cooldown_left_s() == 0
