"""A retry budget: retries may add at most a fixed fraction on top of first attempts.

``max_attempts`` limits retries *per request*. On its own that lets an outage triple the
load on a provider that is already struggling: every request makes 3 calls instead of 1.
A budget limits retries across *all* requests to that provider instead:

* every first attempt at a provider **deposits** ``ratio`` tokens (0.1 by default);
* every retry **spends** 1 token, and is allowed only while a whole token is left;
* ``floor`` tokens are always available, so a quiet gateway (a few requests a minute)
  can still retry its rare transient failures.

Both are counted over a sliding window (``window_s``), so the balance reflects recent
traffic, not everything since startup. Over any window, then:

    retries <= ratio * first_attempts + floor
    calls   <= (1 + ratio) * first_attempts + floor

whatever the error rate. Healthy traffic barely notices (few failures, plenty of tokens);
during an outage retries dry up after ``floor`` and stay at about ``ratio`` of traffic.

A refused retry isn't an error: the executor falls back to the next candidate, or fails
with the error it has (see ``executor.py``, limit ``"budget"``).

The window is kept as a ring of ``slots`` time buckets, not one timestamp per call, so
memory stays fixed however busy the gateway is. The price is granularity: counts leave
the window a whole bucket at a time, between ``window_s - window_s / slots`` and
``window_s`` after they happened.
"""

from collections import deque
from dataclasses import dataclass

from gateway.core.clock import SYSTEM_CLOCK, Clock
from gateway.routing.config import RetryConfig

DEFAULT_SLOTS = 10


@dataclass(slots=True)
class _Bucket:
    index: int  # which slot of time: monotonic() // slot_s
    first_attempts: int = 0
    retries: int = 0


class RetryBudget:
    """One provider's budget. Not thread-safe; fine on one event loop (no awaits inside)."""

    def __init__(
        self,
        *,
        ratio: float,
        floor: int,
        window_s: float,
        clock: Clock = SYSTEM_CLOCK,
        slots: int = DEFAULT_SLOTS,
    ) -> None:
        if not 0 <= ratio <= 1 or floor < 0 or window_s <= 0 or slots < 1:
            msg = (
                f"invalid retry budget: ratio={ratio}, floor={floor}, "
                f"window_s={window_s}, slots={slots}"
            )
            raise ValueError(msg)
        self._ratio = ratio
        self._floor = floor
        self._slots = slots
        self._slot_s = window_s / slots
        self._clock = clock
        self._buckets: deque[_Bucket] = deque()

    def deposit(self) -> None:
        """A first attempt went out: it earns ``ratio`` of a retry."""
        self._current().first_attempts += 1

    def try_spend(self) -> bool:
        """Take one retry from the budget. False (and nothing taken) when it's empty."""
        bucket = self._current()
        if self._balance() < 1:
            return False
        bucket.retries += 1
        return True

    def balance(self) -> float:
        """Retries available right now (may be fractional; a retry needs a whole one)."""
        self._current()
        return self._balance()

    def _balance(self) -> float:
        first_attempts = sum(bucket.first_attempts for bucket in self._buckets)
        retries = sum(bucket.retries for bucket in self._buckets)
        return self._floor + self._ratio * first_attempts - retries

    def _current(self) -> _Bucket:
        """This moment's bucket, after dropping the ones that have left the window."""
        index = int(self._clock.monotonic() // self._slot_s)
        while self._buckets and self._buckets[0].index <= index - self._slots:
            self._buckets.popleft()
        if not self._buckets or self._buckets[-1].index != index:
            self._buckets.append(_Bucket(index))
        return self._buckets[-1]


class RetryBudgets:
    """One budget per provider, made on first use, shared by every request.

    Keyed by provider, not provider+model as the breakers are: a retry is extra load on
    the provider's service, whichever of its models it asks for. Created once at startup
    and kept in ``app.state``: a budget is only useful if it sees many requests.
    """

    def __init__(self, config: RetryConfig, *, clock: Clock = SYSTEM_CLOCK) -> None:
        self._config = config
        self._clock = clock
        self._budgets: dict[str, RetryBudget] = {}

    def get(self, provider: str) -> RetryBudget:
        budget = self._budgets.get(provider)
        if budget is None:
            budget = RetryBudget(
                ratio=self._config.budget_ratio,
                floor=self._config.budget_floor,
                window_s=self._config.budget_window_s,
                clock=self._clock,
            )
            self._budgets[provider] = budget
        return budget
