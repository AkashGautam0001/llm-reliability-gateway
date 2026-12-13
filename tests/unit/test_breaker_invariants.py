"""Circuit breaker invariants under random sequences (Hypothesis stateful testing).

``BreakerMachine`` drives one breaker with random acquires, outcomes (fresh and stale)
and clock jumps, against a random valid config, and checks after every step:

* an open breaker hands out no permits, and a half-open one hands out only probes;
* probes in flight never exceed ``half_open_probes``;
* state changes only follow the diagram: closed→open, open→half-open, half-open→open,
  half-open→closed;
* a closed breaker is never "overdue": it doesn't sit closed with enough failures to open;
* an open breaker never outlives its cooldown;
* half-open closes only after ``half_open_probes`` successful probes, and any failed
  probe reopens it;
* the outcome of a permit from an older generation changes nothing.

The model keeps only what the invariants need (a generation count from the listener,
probes in flight, probe successes), never the breaker's private fields.
"""

import os

import pytest
from hypothesis import Phase, settings
from hypothesis import strategies as st
from hypothesis.stateful import (
    Bundle,
    RuleBasedStateMachine,
    consumes,
    initialize,
    invariant,
    rule,
    run_state_machine_as_test,
)

from gateway.resilience.breaker import BreakerState, CircuitBreaker, Permit
from gateway.routing.config import BreakerConfig
from tests.fakes import FakeClock

CLOSED, OPEN, HALF_OPEN = BreakerState.CLOSED, BreakerState.OPEN, BreakerState.HALF_OPEN
ALLOWED = {(CLOSED, OPEN), (OPEN, HALF_OPEN), (HALF_OPEN, OPEN), (HALF_OPEN, CLOSED)}


@st.composite
def configs(draw: st.DrawFn) -> BreakerConfig:
    window = draw(st.integers(min_value=1, max_value=12))
    return BreakerConfig(
        window=window,
        min_calls=draw(st.integers(min_value=1, max_value=window)),
        failure_rate=draw(st.sampled_from([0.1, 0.25, 0.5, 0.75, 0.9, 1.0])),
        cooldown_s=draw(st.sampled_from([1.0, 5.0, 20.0])),
        half_open_probes=draw(st.integers(min_value=1, max_value=3)),
    )


class BreakerMachine(RuleBasedStateMachine):
    breaker_class: type[CircuitBreaker] = CircuitBreaker
    permits = Bundle("permits")

    def __init__(self) -> None:
        super().__init__()
        self.clock = FakeClock()
        self.transitions: list[tuple[BreakerState, BreakerState, float]] = []
        self.generation = 0  # one per transition the listener reported
        self.probes_in_flight = 0  # issued in this generation, not yet reported
        self.probe_successes = 0
        self.opened_at = 0.0

    def on_change(self, old: BreakerState, new: BreakerState) -> None:
        assert (old, new) in ALLOWED, f"illegal transition {old} -> {new}"
        self.transitions.append((old, new, self.clock.monotonic()))
        self.generation += 1
        self.probes_in_flight = 0
        self.probe_successes = 0
        if new is OPEN:
            self.opened_at = self.clock.monotonic()

    @initialize(config=configs())
    def start(self, config: BreakerConfig) -> None:
        self.config = config
        self.breaker = self.breaker_class(config, clock=self.clock, on_change=self.on_change)

    # --- rules ---------------------------------------------------------------------------------

    @rule(target=permits)
    def acquire(self) -> Permit | None:
        state = self.breaker.state  # may itself end a cooldown
        permit = self.breaker.try_acquire()
        if state is OPEN:
            assert permit is None, "an open breaker let a call through"
        elif state is CLOSED:
            assert permit is not None and not permit.probe
        elif permit is not None:
            assert permit.probe, "a half-open breaker let a non-probe through"
            self.probes_in_flight += 1
        else:
            assert self.probes_in_flight == self.config.half_open_probes, (
                "a half-open breaker refused a probe with slots free"
            )
        return permit

    @rule(permit=consumes(permits), outcome=st.sampled_from(["success", "failure", "ignored"]))
    def report(self, permit: Permit | None, outcome: str) -> None:
        if permit is None:
            return  # a refused acquire: nothing to report
        state = self.breaker.state  # read first: reading can end a cooldown (a transition)
        fresh = permit.generation == self.generation
        before = len(self.transitions)
        # Expectations and model updates happen *before* the call: a transition inside
        # it resets the model's counters through the listener.
        closes = False
        if fresh and permit.probe:
            assert state is HALF_OPEN
            self.probes_in_flight -= 1
            if outcome == "success":
                self.probe_successes += 1
                closes = self.probe_successes >= self.config.half_open_probes

        getattr(self.breaker, f"record_{outcome}")(permit)

        new = [(old, to) for old, to, _ in self.transitions[before:]]
        if not fresh:
            assert new == [], "a stale outcome changed state"
        elif permit.probe and outcome == "failure":
            assert new == [(HALF_OPEN, OPEN)], "a failed probe didn't reopen the breaker"
        elif permit.probe and closes:
            assert new == [(HALF_OPEN, CLOSED)], "enough probes succeeded but it didn't close"
        elif permit.probe:
            assert new == [], "half-open changed state too early"
        # Closed-state outcomes are judged by the "never overdue" invariant.

    @rule(seconds=st.floats(min_value=0, max_value=30, allow_nan=False))
    def wait(self, seconds: float) -> None:
        self.clock.advance(seconds)

    # --- invariants ------------------------------------------------------------------------------

    @invariant()
    def probes_never_exceed_the_limit(self) -> None:
        assert 0 <= self.probes_in_flight <= self.config.half_open_probes

    @invariant()
    def window_is_sane(self) -> None:
        assert 0 <= self.breaker.counted_calls <= self.config.window
        assert 0.0 <= self.breaker.failure_rate() <= 1.0

    @invariant()
    def closed_is_never_overdue(self) -> None:
        if self.breaker.state is CLOSED:
            overdue = (
                self.breaker.counted_calls >= self.config.min_calls
                and self.breaker.failure_rate() > self.config.failure_rate
            )
            assert not overdue, "closed with enough failures to be open"

    @invariant()
    def open_never_outlives_its_cooldown(self) -> None:
        if self.breaker.state is OPEN:
            assert self.clock.monotonic() - self.opened_at < self.config.cooldown_s

    @invariant()
    def only_closed_counts_calls(self) -> None:
        if self.breaker.state is not CLOSED:
            assert self.breaker.counted_calls == 0


# Each example is one random sequence of up to 60 steps. CI (GitHub Actions sets CI=true)
# runs 1500 of them, about 90 000 steps; a local run does 300 to stay quick.
SEQUENCES = 1500 if os.environ.get("CI") else 300
BreakerMachine.TestCase.settings = settings(
    max_examples=SEQUENCES, stateful_step_count=60, deadline=None
)
TestBreakerInvariants = BreakerMachine.TestCase


# --- the invariants can fail ---------------------------------------------------------------------


class UnlimitedProbes(CircuitBreaker):
    """A plausible bug: forgets the probe limit in half-open."""

    def try_acquire(self) -> Permit | None:
        if self.state is BreakerState.HALF_OPEN:
            return Permit(self._generation, probe=True)
        return super().try_acquire()


class NeverReopens(CircuitBreaker):
    """Another: a failed probe is treated like any other failure."""

    def record_failure(self, permit: Permit) -> None:
        if permit.probe:
            self.record_ignored(permit)
            return
        super().record_failure(permit)


@pytest.mark.parametrize("bug", [UnlimitedProbes, NeverReopens], ids=lambda b: b.__name__)
def test_the_machine_catches_a_broken_breaker(bug: type[CircuitBreaker]) -> None:
    class Buggy(BreakerMachine):
        breaker_class = bug

    with pytest.raises(AssertionError):
        # Only "does it fail?" matters here: skip shrinking the failure to a minimal case.
        quick = [Phase.generate]
        run_state_machine_as_test(
            Buggy,
            settings=settings(
                max_examples=300, stateful_step_count=60, deadline=None, phases=quick
            ),
        )
