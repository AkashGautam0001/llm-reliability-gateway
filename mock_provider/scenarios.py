"""Named fault scenarios: one word instead of a list of fault settings.

The registry is the catalogue of failures we consider realistic. The chaos suite and
demos switch a mock to one with ``POST /_mock/scenario {"name": "primary_down"}``.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from mock_provider.faults import FailureMode, FaultConfig


@dataclass(frozen=True, slots=True)
class Scenario:
    name: str
    description: str
    faults: FaultConfig


class UnknownScenarioError(KeyError):
    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.name = name

    def __str__(self) -> str:
        return f"Unknown scenario {self.name!r}. Known: {', '.join(SCENARIOS)}."


HEALTHY = "healthy"

_PRESETS = (
    Scenario(HEALTHY, "No faults.", FaultConfig()),
    Scenario(
        "primary_down",
        "Every request fails fast with 503: a provider outage.",
        FaultConfig(error_rate=1.0, error_status=503),
    ),
    Scenario(
        "flaky_30pct",
        "30% of requests fail with 503; the rest succeed.",
        FaultConfig(error_rate=0.3, error_status=503),
    ),
    Scenario(
        "rate_limited",
        "Every request gets 429 with Retry-After: 2.",
        FaultConfig(error_rate=1.0, error_status=429, retry_after_s=2),
    ),
    Scenario(
        "slow",
        "Every response takes 2-2.5 s, but succeeds.",
        FaultConfig(latency_ms=2000, jitter_ms=500),
    ),
    Scenario(
        "brownout",
        "Slow (0.8-1.2 s) and 10% of requests fail: degraded, not down.",
        FaultConfig(latency_ms=800, jitter_ms=400, error_rate=0.1, error_status=503),
    ),
    Scenario(
        "hanging",
        "Accepts requests and never answers; only client timeouts end them.",
        FaultConfig(error_rate=1.0, failure=FailureMode.HANG),
    ),
    Scenario(
        "connection_resets",
        "Every response is cut off by a dropped connection.",
        FaultConfig(error_rate=1.0, failure=FailureMode.RESET),
    ),
    Scenario(
        "garbage_responses",
        "Every response is a 200 with a broken JSON body.",
        FaultConfig(error_rate=1.0, failure=FailureMode.MALFORMED),
    ),
    Scenario(
        "slow_first_token",
        "Streams start at once but the first chunk takes 5 s.",
        FaultConfig(ttft_ms=5000),
    ),
    Scenario(
        "stalled_stream",
        "Streams send their first chunk, then 10 s between chunks.",
        FaultConfig(chunk_delay_ms=10_000),
    ),
    Scenario(
        "stream_cut",
        "Streams drop the connection after 3 events.",
        FaultConfig(cut_after_chunks=3),
    ),
    Scenario(
        "outage_recovers",
        "Fails with 503 for 30 s after being set, then recovers on its own.",
        FaultConfig(error_rate=1.0, error_status=503, recover_after_s=30),
    ),
)

# Read-only view: code can look scenarios up but can't add or replace one at runtime.
SCENARIOS: Mapping[str, Scenario] = MappingProxyType({s.name: s for s in _PRESETS})


def get_scenario(name: str) -> Scenario:
    try:
        return SCENARIOS[name]
    except KeyError:
        raise UnknownScenarioError(name) from None
