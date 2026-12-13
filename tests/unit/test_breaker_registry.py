"""The breaker registry: one breaker per (provider, model), made once and kept."""

from typing import Any

import pytest

from gateway.resilience import breaker as breaker_module
from gateway.resilience.breaker import BreakerRegistry, BreakerState
from gateway.routing.config import BreakerConfig
from tests.fakes import FakeClock

CONFIG = BreakerConfig(window=2, min_calls=2, cooldown_s=10, half_open_probes=1)


def trip(registry: BreakerRegistry, provider: str, model: str) -> None:
    breaker = registry.get(provider, model)
    for _ in range(2):
        permit = breaker.try_acquire()
        assert permit is not None
        breaker.record_failure(permit)


def test_the_same_pair_gets_the_same_breaker() -> None:
    registry = BreakerRegistry(CONFIG)
    # Equal tuples, built separately, are the same key.
    assert registry.get("mock", "small") is registry.get("mock", "small")


def test_each_model_of_a_provider_has_its_own() -> None:
    registry = BreakerRegistry(CONFIG)
    trip(registry, "mock", "small")

    assert registry.states() == {("mock", "small"): BreakerState.OPEN}
    assert registry.get("mock", "large").state is BreakerState.CLOSED
    assert registry.get("other", "small").state is BreakerState.CLOSED


def test_breakers_use_the_registry_clock() -> None:
    clock = FakeClock()
    registry = BreakerRegistry(CONFIG, clock=clock)
    trip(registry, "mock", "small")

    clock.advance(10)

    assert registry.states() == {("mock", "small"): BreakerState.HALF_OPEN}


class RecordingLog:
    def __init__(self) -> None:
        self.events: list[tuple[str, str, dict[str, Any]]] = []

    def warning(self, event: str, **fields: Any) -> None:
        self.events.append(("warning", event, fields))

    def info(self, event: str, **fields: Any) -> None:
        self.events.append(("info", event, fields))


def test_state_changes_are_logged_with_the_candidate(monkeypatch: pytest.MonkeyPatch) -> None:
    recorded = RecordingLog()
    monkeypatch.setattr(breaker_module, "log", recorded)
    clock = FakeClock()
    registry = BreakerRegistry(CONFIG, clock=clock)

    trip(registry, "mock", "small")
    clock.advance(10)
    breaker = registry.get("mock", "small")
    probe = breaker.try_acquire()
    assert probe is not None
    breaker.record_success(probe)

    candidate = {"provider": "mock", "model": "small"}
    assert recorded.events == [
        ("warning", "breaker_state_changed", {**candidate, "old": "closed", "new": "open"}),
        ("info", "breaker_state_changed", {**candidate, "old": "open", "new": "half_open"}),
        ("info", "breaker_state_changed", {**candidate, "old": "half_open", "new": "closed"}),
    ]
