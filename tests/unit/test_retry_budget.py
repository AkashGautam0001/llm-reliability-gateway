"""The retry budget on its own: deposits, spends, the floor, and the sliding window."""

import pytest

from gateway.resilience.retry_budget import RetryBudget, RetryBudgets
from gateway.routing.config import RetryConfig
from tests.fakes import FakeClock


def budget(
    *, ratio: float = 0.1, floor: int = 0, window_s: float = 10.0, slots: int = 10
) -> tuple[RetryBudget, FakeClock]:
    clock = FakeClock()
    return RetryBudget(ratio=ratio, floor=floor, window_s=window_s, clock=clock, slots=slots), clock


def spend_all(retry_budget: RetryBudget) -> int:
    spent = 0
    while retry_budget.try_spend():
        spent += 1
    return spent


def test_an_empty_budget_refuses_a_retry() -> None:
    retry_budget, _ = budget(floor=0)

    assert retry_budget.balance() == 0
    assert retry_budget.try_spend() is False


def test_the_floor_is_always_available() -> None:
    retry_budget, _ = budget(floor=3)

    assert spend_all(retry_budget) == 3


def test_each_first_attempt_deposits_the_ratio() -> None:
    retry_budget, _ = budget(ratio=0.1, floor=0)
    for _ in range(25):
        retry_budget.deposit()

    assert retry_budget.balance() == pytest.approx(2.5)
    assert spend_all(retry_budget) == 2  # a retry needs a whole token
    assert retry_budget.balance() == pytest.approx(0.5)


def test_a_refused_retry_takes_nothing() -> None:
    retry_budget, _ = budget(ratio=0.5, floor=0)
    retry_budget.deposit()

    assert retry_budget.try_spend() is False
    retry_budget.deposit()  # 0.5 + 0.5: now a whole one
    assert retry_budget.try_spend() is True


def test_retries_never_exceed_ratio_of_traffic_plus_floor() -> None:
    retry_budget, _ = budget(ratio=0.2, floor=5)
    retries = 0
    for _ in range(1_000):
        retry_budget.deposit()
        retries += spend_all(retry_budget)

    assert retries == 0.2 * 1_000 + 5


def test_old_traffic_leaves_the_window() -> None:
    retry_budget, clock = budget(ratio=1, floor=0, window_s=10)
    for _ in range(4):
        retry_budget.deposit()

    clock.advance(9)
    assert retry_budget.balance() == 4  # still inside the window
    clock.advance(1)
    assert retry_budget.balance() == 0  # a whole window later: gone


def test_spent_retries_come_back_when_they_leave_the_window() -> None:
    retry_budget, clock = budget(ratio=0, floor=2, window_s=10)
    assert spend_all(retry_budget) == 2

    clock.advance(5)
    assert retry_budget.try_spend() is False
    clock.advance(5)
    assert spend_all(retry_budget) == 2


def test_the_window_slides_a_bucket_at_a_time() -> None:
    # 10 s in 10 buckets: a deposit leaves between 9 and 10 seconds later.
    retry_budget, clock = budget(ratio=1, floor=0, window_s=10, slots=10)
    retry_budget.deposit()
    clock.advance(5)
    retry_budget.deposit()

    clock.advance(5)  # the first deposit's bucket is out, the second's is not
    assert retry_budget.balance() == 1
    clock.advance(5)
    assert retry_budget.balance() == 0


def test_a_long_idle_gap_empties_the_window() -> None:
    retry_budget, clock = budget(ratio=1, floor=1, window_s=10)
    for _ in range(50):
        retry_budget.deposit()

    clock.advance(3_600)
    assert retry_budget.balance() == 1  # only the floor


@pytest.mark.parametrize(
    "kwargs",
    [
        {"ratio": -0.1},
        {"ratio": 1.1},
        {"floor": -1},
        {"window_s": 0},
        {"slots": 0},
    ],
)
def test_nonsense_settings_are_rejected(kwargs: dict[str, float]) -> None:
    settings: dict[str, float] = {"ratio": 0.1, "floor": 1, "window_s": 10, "slots": 10}
    settings.update(kwargs)

    with pytest.raises(ValueError, match="invalid retry budget"):
        RetryBudget(
            ratio=settings["ratio"],
            floor=int(settings["floor"]),
            window_s=settings["window_s"],
            slots=int(settings["slots"]),
        )


def test_the_registry_gives_one_budget_per_provider() -> None:
    clock = FakeClock()
    budgets = RetryBudgets(
        RetryConfig(budget_ratio=0.5, budget_floor=2, budget_window_s=10), clock=clock
    )

    assert budgets.get("openai") is budgets.get("openai")
    assert budgets.get("openai") is not budgets.get("anthropic")
    assert budgets.get("openai").balance() == 2  # from the config's floor

    budgets.get("openai").deposit()
    assert budgets.get("openai").balance() == 2.5
    clock.advance(10)  # the registry's clock drives every budget
    assert budgets.get("openai").balance() == 2
