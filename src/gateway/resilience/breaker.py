"""A circuit breaker per candidate: stop calling a provider that keeps failing.

Without one, every request to a dead provider pays the full cost of finding out (a
connect timeout, a 30 s first-token wait) before falling back. A breaker remembers: after
enough recent failures it *opens*, and calls are refused at once, for free, until a
cooldown has passed. Then a few *probe* calls test the water before traffic returns.

    CLOSED ──(failure rate > threshold over the last `window` calls,
    │         once at least `min_calls` are in it)──▶ OPEN
    ▲                                                  │
    │                                       cooldown_s passes
    │                                                  ▼
    └──(all `half_open_probes` probes succeed)──── HALF_OPEN ──(any probe fails)──▶ OPEN

What counts (see ``counts_as_failure``): timeouts, connection errors, 5xx and unparseable
answers are failures. A rate limit (429) is neither: it says "slow down", not "broken",
and opening on it would turn backpressure into an outage. Errors about *our request*
(400, content policy) mean the provider worked, so they count as successes.

Calls ask for a ``Permit`` before going out and report its outcome after. A permit
belongs to one *generation* of the state machine: every transition starts a new one, and
the outcome of a call that started in an older generation is dropped. So a slow call
that began while the breaker was closed can't close it again by succeeding after it
opened, or be mistaken for a probe.

No lock: the asyncio event loop runs one task at a time, and nothing here awaits, so
each method runs start to finish without another task in between. "Check there's a free
probe slot, then take it" can't be split by a second caller. A lock would only be needed
if the critical section awaited something.

State is per gateway instance, in memory. Each instance learns a provider's health from
its own traffic: no shared store to fail or to wait on, at the cost of each instance
needing its own ``min_calls`` failures before it opens.
"""

from collections import deque
from collections.abc import Callable
from enum import StrEnum
from functools import partial
from typing import assert_never

from gateway.core.clock import SYSTEM_CLOCK, Clock
from gateway.core.logging import get_logger
from gateway.domain import ErrorCategory, ProviderError
from gateway.routing.config import BreakerConfig

log = get_logger("gateway.breaker")


class BreakerState(StrEnum):
    CLOSED = "closed"  # normal: calls go out, outcomes are counted
    OPEN = "open"  # failing: calls are refused until the cooldown ends
    HALF_OPEN = "half_open"  # testing: a few probe calls decide


StateListener = Callable[[BreakerState, BreakerState], None]  # (old, new)


def counts_as_failure(error: ProviderError) -> bool | None:
    """Whether ``error`` says the provider is unhealthy: True (a failure), False (it
    worked: the problem was the request), or None (no signal either way)."""
    match error.category:
        case (
            ErrorCategory.TIMEOUT
            | ErrorCategory.CONNECTION
            | ErrorCategory.SERVER
            | ErrorCategory.MALFORMED
        ):
            return True
        case ErrorCategory.BAD_REQUEST | ErrorCategory.CONTENT_POLICY:
            return False  # it answered, correctly: our request was the problem
        case ErrorCategory.RATE_LIMITED:
            return None  # backpressure, not breakage
        case ErrorCategory.AUTH:
            return None  # our key or billing: a config problem, not the provider's health
        case _:
            assert_never(error.category)


class Permit:
    """Leave to make one call. Report its outcome exactly once."""

    __slots__ = ("_settled", "generation", "probe")

    def __init__(self, generation: int, *, probe: bool) -> None:
        self.generation = generation
        self.probe = probe  # a half-open probe: its outcome decides the next state
        self._settled = False

    def settle(self) -> None:
        if self._settled:
            msg = "this permit's outcome was already recorded"
            raise RuntimeError(msg)
        self._settled = True


class CircuitBreaker:
    def __init__(
        self,
        config: BreakerConfig,
        *,
        clock: Clock = SYSTEM_CLOCK,
        on_change: StateListener | None = None,
    ) -> None:
        self._config = config
        self._clock = clock
        self._on_change = on_change
        self._state = BreakerState.CLOSED
        self._generation = 0
        # Recent outcomes while closed: True = failure. maxlen makes it a sliding window:
        # appending the 21st outcome silently drops the 1st.
        self._window: deque[bool] = deque(maxlen=config.window)
        self._opened_at = 0.0
        self._probes_in_flight = 0
        self._probe_successes = 0

    @property
    def state(self) -> BreakerState:
        """The current state. An open breaker whose cooldown has passed reports (and
        becomes) half-open: the cooldown ends by itself, without a call to trigger it."""
        if (
            self._state is BreakerState.OPEN
            and self._clock.monotonic() - self._opened_at >= self._config.cooldown_s
        ):
            self._transition(BreakerState.HALF_OPEN)
        return self._state

    @property
    def counted_calls(self) -> int:
        """Outcomes in the current window (closed state only; 0 otherwise)."""
        return len(self._window)

    def cooldown_left_s(self) -> float:
        """Seconds until an open breaker lets probes through; 0 when it isn't open."""
        if self.state is not BreakerState.OPEN:
            return 0.0
        return self._config.cooldown_s - (self._clock.monotonic() - self._opened_at)

    def failure_rate(self) -> float:
        """Failures in the current window, as a fraction; 0 when it's empty."""
        return sum(self._window) / len(self._window) if self._window else 0.0

    def try_acquire(self) -> Permit | None:
        """A permit to call, or None: open, or half-open with every probe slot taken."""
        match self.state:
            case BreakerState.CLOSED:
                return Permit(self._generation, probe=False)
            case BreakerState.OPEN:
                return None
            case BreakerState.HALF_OPEN:
                if self._probes_in_flight >= self._config.half_open_probes:
                    return None
                self._probes_in_flight += 1
                return Permit(self._generation, probe=True)
            case _:
                assert_never(self._state)

    def record(self, permit: Permit, error: ProviderError | None = None) -> None:
        """Report a call's outcome: success when ``error`` is None, otherwise as
        ``counts_as_failure`` says."""
        if error is None:
            self.record_success(permit)
            return
        verdict = counts_as_failure(error)
        if verdict is None:
            self.record_ignored(permit)
        elif verdict:
            self.record_failure(permit)
        else:
            self.record_success(permit)

    def record_success(self, permit: Permit) -> None:
        if not self._accept(permit):
            return
        if permit.probe:
            self._probe_successes += 1
            if self._probe_successes >= self._config.half_open_probes:
                self._transition(BreakerState.CLOSED)
        else:
            self._count(failure=False)

    def record_failure(self, permit: Permit) -> None:
        if not self._accept(permit):
            return
        if permit.probe:
            self._transition(BreakerState.OPEN)  # still broken: another full cooldown
            return
        self._count(failure=True)

    def _count(self, *, failure: bool) -> None:
        """Add a closed-state outcome to the window and judge it.

        Judged after *every* outcome, successes too: a success can be the call that
        brings the window up to ``min_calls`` while the rate is over the threshold
        (3 ok, 1 failed, 1 ok with min_calls 5 and a 10% threshold). Judging only on
        failures would leave the breaker closed and overdue until the next failure.
        """
        self._window.append(failure)
        if (
            len(self._window) >= self._config.min_calls
            and self.failure_rate() > self._config.failure_rate
        ):
            self._transition(BreakerState.OPEN)

    def record_ignored(self, permit: Permit) -> None:
        """An outcome that says nothing about health (a 429): frees a probe slot, counts
        for nothing."""
        self._accept(permit)

    def _accept(self, permit: Permit) -> bool:
        """Settle the permit; True if its outcome still matters."""
        permit.settle()
        if permit.generation != self._generation:
            return False  # started before the last transition: stale
        if permit.probe:
            self._probes_in_flight -= 1
        return True

    def _transition(self, new: BreakerState) -> None:
        old = self._state
        self._state = new
        self._generation += 1
        self._window.clear()
        self._probes_in_flight = 0
        self._probe_successes = 0
        if new is BreakerState.OPEN:
            self._opened_at = self._clock.monotonic()
        if self._on_change is not None:
            self._on_change(old, new)


BreakerKey = tuple[str, str]  # (provider, model)


class BreakerRegistry:
    """One breaker per (provider, model), made on first use, shared by every request.

    Keyed by the pair, not the provider: one model of a provider can be down (overloaded,
    withdrawn) while its others answer, and a provider-wide breaker would cut them all.
    The key is a tuple because tuples of strings are hashable and compare by value:
    ``("mock", "mock-small")`` built in two places finds the same breaker.

    Created once at startup and kept in ``app.state``: a breaker is only useful if it
    outlives the request that tripped it.
    """

    def __init__(self, config: BreakerConfig, *, clock: Clock = SYSTEM_CLOCK) -> None:
        self._config = config
        self._clock = clock
        self._breakers: dict[BreakerKey, CircuitBreaker] = {}

    def get(self, provider: str, model: str) -> CircuitBreaker:
        key = (provider, model)
        breaker = self._breakers.get(key)
        if breaker is None:
            breaker = CircuitBreaker(
                self._config, clock=self._clock, on_change=partial(_log_change, key)
            )
            self._breakers[key] = breaker
        return breaker

    def states(self) -> dict[BreakerKey, BreakerState]:
        """Every breaker made so far and its state."""
        return {key: breaker.state for key, breaker in self._breakers.items()}


def _log_change(key: BreakerKey, old: BreakerState, new: BreakerState) -> None:
    provider, model = key
    # Opening is the one to notice: traffic is now leaving this candidate.
    emit = log.warning if new is BreakerState.OPEN else log.info
    emit("breaker_state_changed", provider=provider, model=model, old=old.value, new=new.value)
