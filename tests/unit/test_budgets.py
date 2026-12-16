"""Budget periods in UTC, limit parsing, and the budgets CLI's checks before any query."""

from datetime import UTC, datetime, timedelta, timezone
from decimal import Decimal

import pytest
from typer.testing import CliRunner

from gateway import cli
from gateway.admin.service import AdminError, parse_limit_usd
from gateway.core.budgets import BudgetPeriod, period_bounds, period_label

DAILY, MONTHLY = BudgetPeriod.DAILY, BudgetPeriod.MONTHLY


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)  # type: ignore[misc]


# --- periods ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("period", "now", "start", "end", "label"),
    [
        (DAILY, utc(2026, 12, 16, 9, 30), utc(2026, 12, 16), utc(2026, 12, 17), "2026-12-16"),
        (DAILY, utc(2026, 12, 31, 23, 59, 59), utc(2026, 12, 31), utc(2027, 1, 1), "2026-12-31"),
        (DAILY, utc(2026, 12, 16), utc(2026, 12, 16), utc(2026, 12, 17), "2026-12-16"),
        (MONTHLY, utc(2026, 12, 16, 9), utc(2026, 12, 1), utc(2027, 1, 1), "2026-12"),
        (MONTHLY, utc(2026, 1, 31, 12), utc(2026, 1, 1), utc(2026, 2, 1), "2026-01"),
        (MONTHLY, utc(2028, 2, 29, 23), utc(2028, 2, 1), utc(2028, 3, 1), "2028-02"),
        (MONTHLY, utc(2027, 2, 1), utc(2027, 2, 1), utc(2027, 3, 1), "2027-02"),
    ],
    ids=["mid-day", "new-year-eve", "midnight", "mid-month", "jan-31", "leap-feb", "first"],
)
def test_periods_are_calendar_periods_in_utc(
    period: BudgetPeriod, now: datetime, start: datetime, end: datetime, label: str
) -> None:
    assert period_bounds(period, now) == (start, end)
    assert period_label(period, now) == label


def test_a_local_time_is_placed_in_its_utc_period() -> None:
    # 16 Dec 20:00 in New York (UTC-5) is already 17 Dec in UTC: the next day's budget.
    evening = datetime(2026, 12, 16, 20, tzinfo=timezone(timedelta(hours=-5)))
    # 1 Jan 03:00 in Kolkata (UTC+5:30) is still 31 Dec in UTC: December's budget.
    new_year = datetime(2027, 1, 1, 3, tzinfo=timezone(timedelta(hours=5, minutes=30)))

    assert period_label(DAILY, evening) == "2026-12-17"
    assert period_label(MONTHLY, new_year) == "2026-12"
    assert period_bounds(DAILY, evening)[0].tzinfo is UTC


def test_a_naive_time_is_refused() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        period_bounds(DAILY, datetime(2026, 12, 16))  # naive, on purpose


# --- limits ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "amount"),
    [("25", "25"), ("0.50", "0.50"), ("$10", "10"), (" 1.000000001 ", "1.000000001")],
)
def test_limits_are_read_exactly(text: str, amount: str) -> None:
    assert parse_limit_usd(text) == Decimal(amount)


@pytest.mark.parametrize(
    ("text", "problem"),
    [
        ("ten", "not an amount of USD"),
        ("0", "positive"),
        ("-5", "positive"),
        ("NaN", "positive"),
        ("Infinity", "positive"),
        ("1000000000", "at most"),
        ("0.0000000001", "billionth"),
    ],
)
def test_bad_limits_are_refused(text: str, problem: str) -> None:
    with pytest.raises(AdminError, match=problem):
        parse_limit_usd(text)


# --- the CLI, before any query -------------------------------------------------------------------

runner = CliRunner()


def invoke(*args: str) -> tuple[int, str, str]:
    result = runner.invoke(cli.app, list(args))
    return result.exit_code, result.stdout, result.stderr


def test_set_refuses_a_bad_limit_without_touching_the_database() -> None:
    code, out, err = invoke(
        "budgets", "set", "--tenant", "acme", "--period", "daily", "--limit-usd", "-1"
    )

    assert code == 1
    assert out == ""
    assert "positive amount of USD" in err


def test_set_refuses_an_unknown_period() -> None:
    code, _, err = invoke(
        "budgets", "set", "--tenant", "acme", "--period", "weekly", "--limit-usd", "1"
    )

    assert code == 2
    assert "weekly" in err
