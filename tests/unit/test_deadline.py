"""The Deadline value object and X-Request-Deadline parsing, on a fake clock."""

import dataclasses
import time

import pytest

from gateway.core.clock import SYSTEM_CLOCK, SystemClock
from gateway.core.deadline import Deadline, parse_deadline_header
from gateway.core.errors import InvalidDeadlineError
from tests.fakes import FakeClock

# --- Deadline ------------------------------------------------------------------------------


def test_remaining_counts_down_with_the_clock() -> None:
    clock = FakeClock()
    deadline = Deadline.after(10, clock=clock)
    assert deadline.remaining() == 10
    clock.advance(3)
    assert deadline.remaining() == 7
    clock.advance(6.5)
    assert deadline.remaining() == pytest.approx(0.5)


def test_expires_exactly_at_the_budget() -> None:
    clock = FakeClock()
    deadline = Deadline.after(2, clock=clock)
    clock.advance(1.999)
    assert not deadline.expired
    clock.advance(0.001)
    assert deadline.expired
    assert deadline.remaining() == 0


def test_remaining_never_goes_negative() -> None:
    clock = FakeClock()
    deadline = Deadline.after(1, clock=clock)
    clock.advance(100)
    assert deadline.expired
    assert deadline.remaining() == 0


def test_a_zero_budget_is_expired_at_once() -> None:
    deadline = Deadline.after(0, clock=FakeClock())
    assert deadline.expired
    assert deadline.remaining() == 0


def test_a_negative_budget_is_a_bug() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        Deadline.after(-1, clock=FakeClock())


def test_expiry_is_fixed_on_the_clock_at_creation() -> None:
    clock = FakeClock(start=500)
    deadline = Deadline.after(30, clock=clock)
    assert deadline.expires_at == 530
    assert deadline.budget_s == 30


@pytest.mark.parametrize(
    ("elapsed", "timeout", "expected"),
    [
        (0, 5, 5),  # plenty left: the step's own limit applies
        (8, 5, 2),  # 2 s left: the deadline wins
        (10, 5, 0),  # expired: no time for the step at all
        (0, 10, 10),  # equal: either
    ],
)
def test_clamp_never_lets_a_step_outlive_the_deadline(
    elapsed: float, timeout: float, expected: float
) -> None:
    clock = FakeClock()
    deadline = Deadline.after(10, clock=clock)
    clock.advance(elapsed)
    assert deadline.clamp(timeout) == expected


def test_deadline_is_immutable() -> None:
    deadline = Deadline.after(5, clock=FakeClock())
    with pytest.raises(dataclasses.FrozenInstanceError):
        deadline.expires_at = 99  # type: ignore[misc]


def test_equality_ignores_the_clock() -> None:
    assert Deadline.after(5, clock=FakeClock(1)) == Deadline.after(5, clock=FakeClock(1))
    assert "clock" not in repr(Deadline.after(5, clock=FakeClock()))


def test_defaults_to_the_system_clock() -> None:
    deadline = Deadline.after(60)
    assert deadline.clock is SYSTEM_CLOCK
    assert 59 < deadline.remaining() <= 60


def test_system_clock_is_time_monotonic() -> None:
    before = time.monotonic()
    now = SystemClock().monotonic()
    assert before <= now <= time.monotonic()


def test_fake_clock_refuses_to_go_backwards() -> None:
    with pytest.raises(ValueError, match="backwards"):
        FakeClock().advance(-1)


# --- X-Request-Deadline ----------------------------------------------------------------------


def parse(value: str | None) -> float:
    return parse_deadline_header(value, default_s=60, max_s=300)


def test_absent_header_gets_the_default() -> None:
    assert parse(None) == 60


@pytest.mark.parametrize(("value", "expected"), [("20", 20), ("2.5", 2.5), ("0.1", 0.1)])
def test_decimal_seconds_are_accepted(value: str, expected: float) -> None:
    assert parse(value) == expected


@pytest.mark.parametrize("value", ["300", "301", "3600", "999999999"])
def test_too_long_is_capped_at_the_max(value: str) -> None:
    assert parse(value) == 300


@pytest.mark.parametrize(
    "value",
    [
        "",
        "0",
        "0.0",
        "-5",
        "abc",
        "nan",
        "inf",
        "1e3",
        "1_000",
        " 20",
        "20s",
        ".5",
        "5.",
        "1,5",
        "1" * 10,  # more digits than any sane budget
    ],
)
def test_anything_else_is_a_400(value: str) -> None:
    with pytest.raises(InvalidDeadlineError) as info:
        parse(value)
    assert info.value.status == 400
    assert "X-Request-Deadline" in info.value.message


def test_error_message_truncates_what_the_client_sent() -> None:
    with pytest.raises(InvalidDeadlineError) as info:
        parse("x" * 10_000)
    assert len(info.value.message) < 200


def test_fits_is_strict_and_exact_on_the_clocks_scale() -> None:
    clock = FakeClock()
    budget = 1.0126491361313286  # remaining() rounds this up past the budget: found by Hypothesis
    deadline = Deadline.after(budget, clock=clock)
    assert deadline.fits(budget - 0.001)
    assert not deadline.fits(budget)  # ending exactly at the deadline is too late
    clock.advance(budget - 0.001)
    assert not deadline.expired
