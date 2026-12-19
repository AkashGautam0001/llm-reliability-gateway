"""Prometheus metrics: what ``GET /metrics`` reports.

Three kinds, for three kinds of question:

* a **counter** only goes up (requests, tokens, dollars). Its value means little, its
  rate does: ``rate(gateway_requests_total[5m])``. A restart resets it to 0, which
  ``rate`` understands;
* a **gauge** is a value right now, up or down (a breaker's state, calls in flight);
* a **histogram** counts observations per bucket, which is what percentiles over many
  instances are computed from. (Averages of each instance's own p95 mean nothing.)

Every distinct combination of label values is its own time series, kept in memory here
and in Prometheus. So a label may only take values from a small, known set: aliases and
providers come from the routing config, the rest from enums. Never a key, a tenant, a
request id, or anything a client typed (an unknown ``model`` is reported as ``none``).
Per-key numbers are in ``GET /v1/usage`` and the logs.

Most metrics are recorded once per request, at its end, from the request context.
Upstream attempts, retries and fallbacks are recorded by the executor as they happen: a
shared call can outlive the request that started it. The gauges are read at scrape time
from the objects that own the state, so they can't drift from it.

One ``GatewayMetrics`` per app, with a registry of its own rather than the library's
global one, so two apps in one process (the tests) don't share counts.
"""

from collections.abc import Callable, Iterator
from typing import Final

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Histogram,
    disable_created_metrics,
    generate_latest,
)
from prometheus_client.core import CounterMetricFamily, GaugeMetricFamily, Metric
from prometheus_client.registry import Collector

from gateway.core.context import RequestContext
from gateway.live_config import LiveConfig
from gateway.resilience.breaker import BreakerState
from gateway.usage.publisher import PublisherStats

__all__ = ["CONTENT_TYPE_LATEST", "NONE", "GatewayMetrics"]

# By default the client exports a second series, `*_created`, for every counter and
# histogram series. Nothing here uses them.
disable_created_metrics()  # type: ignore[no-untyped-call]  # the library left it unannotated

# A label that doesn't apply: no known alias, no provider called, no cache consulted.
NONE: Final = "none"

# Seconds. From a cache hit (a few ms) to a long completion (the 300 s deadline cap).
DURATION_BUCKETS: Final = (
    0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 20, 30, 60, 120, 300,
)  # fmt: skip
TTFT_BUCKETS: Final = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 1, 1.5, 2.5, 5, 10, 30)

BREAKER_VALUES: Final = {
    BreakerState.CLOSED: 0,
    BreakerState.HALF_OPEN: 1,
    BreakerState.OPEN: 2,
}


class GatewayMetrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self._state = _StateCollector()
        self.registry.register(self._state)
        self._requests = Counter(
            "gateway_requests_total",
            "Chat requests finished. A stream that failed midway is 2xx: its status was "
            "already sent (see gateway_upstream_attempts_total).",
            ["alias", "provider", "status_class", "cache"],
            registry=self.registry,
        )
        self._duration = Histogram(
            "gateway_request_duration_seconds",
            "From a chat request's arrival to its last byte, for requests naming a known alias.",
            ["alias", "stream"],
            buckets=DURATION_BUCKETS,
            registry=self.registry,
        )
        self._ttft = Histogram(
            "gateway_ttft_seconds",
            "From a streamed request's arrival to its first byte. Provider none: cached.",
            ["alias", "provider"],
            buckets=TTFT_BUCKETS,
            registry=self.registry,
        )
        self._attempts = Counter(
            "gateway_upstream_attempts_total",
            "Calls to a provider, by how they ended: ok, an error category, or aborted "
            "(no verdict, usually because the client left).",
            ["provider", "outcome"],
            registry=self.registry,
        )
        self._fallbacks = Counter(
            "gateway_fallback_total",
            "Moves to a later candidate, from the one before it that failed or was skipped.",
            ["alias", "from_provider", "to_provider"],
            registry=self.registry,
        )
        self._retries = Counter(
            "gateway_retries_total",
            "Attempts repeated at the same candidate, by the failure that caused them.",
            ["provider", "reason"],
            registry=self.registry,
        )
        self._tokens = Counter(
            "gateway_tokens_total",
            "Tokens in answers, cached answers included (as in /v1/usage).",
            ["direction", "alias"],
            registry=self.registry,
        )
        self._cost = Counter(
            "gateway_cost_usd_total",
            "What answers cost, in USD. Approximate (a float): the exact sums are in /v1/usage.",
            ["alias", "provider"],
            registry=self.registry,
        )
        self._cache = Counter(
            "gateway_cache_requests_total",
            "What the response cache did: hit, miss, bypass or coalesced.",
            ["result"],
            registry=self.registry,
        )
        self._rate_limited = Counter(
            "gateway_ratelimit_rejections_total",
            "Requests refused by a key's per-minute limit: on requests or on tokens.",
            ["reason"],
            registry=self.registry,
        )
        self._over_budget = Counter(
            "gateway_budget_rejections_total",
            "Requests refused by a spending budget: the key's or its tenant's.",
            ["scope"],
            registry=self.registry,
        )
        self._config_reloads = Counter(
            "gateway_config_reloads_total",
            "Config reloads asked for: ok, or rejected (the config in use was kept).",
            ["outcome"],
            registry=self.registry,
        )
        for outcome in ("ok", "rejected"):  # at 0 from the start, so an alert sees the first
            self._config_reloads.labels(outcome)

    def watch(self, *, config: Callable[[], LiveConfig], usage: PublisherStats | None) -> None:
        """Read these at every scrape from now on. Called once they exist, at startup.

        ``config`` is a function, since a reload can replace the breakers and bulkheads."""
        self._state.config = config
        self._state.usage = usage

    def render(self, *, usage_lag_s: float | None) -> bytes:
        """The exposition text. ``usage_lag_s`` None: unknown, so left out."""
        self._state.usage_lag_s = usage_lag_s
        return generate_latest(self.registry)

    def observe_request(self, context: RequestContext, *, status: int) -> None:
        """Count a finished chat request, from what its context recorded."""
        alias = context.alias or NONE
        provider = context.provider or NONE
        cache = NONE if context.cache is None else context.cache.lower()
        self._requests.labels(alias, provider, f"{status // 100}xx", cache).inc()
        if context.cache is not None:
            self._cache.labels(cache).inc()
        if context.rate_limited_by is not None:
            self._rate_limited.labels(context.rate_limited_by).inc()
        if context.over_budget_of is not None:
            self._over_budget.labels(context.over_budget_of).inc()
        if context.alias is None:
            return  # refused at the door: its few milliseconds say nothing about serving
        self._duration.labels(alias, "true" if context.stream else "false").observe(
            context.elapsed_ms() / 1000
        )
        if context.ttft_ms is not None:
            self._ttft.labels(alias, provider).observe(context.ttft_ms / 1000)
        if context.usage is not None:
            self._tokens.labels("input", alias).inc(context.usage.input_tokens)
            self._tokens.labels("output", alias).inc(context.usage.output_tokens)
        if context.cost_usd:
            self._cost.labels(alias, provider).inc(float(context.cost_usd))

    def config_reload(self, outcome: str) -> None:
        self._config_reloads.labels(outcome).inc()

    def attempt(self, provider: str, outcome: str) -> None:
        self._attempts.labels(provider, outcome).inc()

    def retry(self, provider: str, reason: str) -> None:
        self._retries.labels(provider, reason).inc()

    def fallback(self, alias: str, from_provider: str, to_provider: str) -> None:
        self._fallbacks.labels(alias, from_provider, to_provider).inc()


class _StateCollector(Collector):
    """Metrics that are some object's current state, read when Prometheus asks."""

    def __init__(self) -> None:
        self.config: Callable[[], LiveConfig] | None = None
        self.usage: PublisherStats | None = None
        self.usage_lag_s: float | None = None

    def collect(self) -> Iterator[Metric]:
        config = None if self.config is None else self.config()
        circuits = GaugeMetricFamily(
            "gateway_circuit_state",
            "Circuit breaker per candidate called so far: 0 closed, 1 half-open, 2 open.",
            labels=["provider", "model"],
        )
        if config is not None:
            for key, state in config.breakers.states().items():
                circuits.add_metric(key, BREAKER_VALUES[state])
        yield circuits

        in_flight = GaugeMetricFamily(
            "gateway_inflight_requests",
            "Calls in flight per provider, open streams included.",
            labels=["provider"],
        )
        if config is not None:
            for provider, in_use in config.bulkheads.in_use().items():
                in_flight.add_metric([provider], in_use)
        yield in_flight

        if self.usage is not None:
            events = CounterMetricFamily(
                "gateway_usage_events_total",
                "Usage events by what became of them. Failed and dropped ones are lost.",
                labels=["outcome"],
            )
            events.add_metric(["published"], self.usage.published)
            events.add_metric(["failed"], self.usage.failed)
            events.add_metric(["dropped"], self.usage.dropped)
            yield events

        if self.usage_lag_s is not None:
            yield GaugeMetricFamily(
                "gateway_usage_pipeline_lag_seconds",
                "Age of the oldest usage event not yet in PostgreSQL; 0 when all are. The "
                "same from every instance: aggregate with max.",
                value=self.usage_lag_s,
            )
