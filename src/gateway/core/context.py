"""Per-request context that follows the request through every await.

``RequestContextMiddleware`` creates one ``RequestContext`` per request and puts it in a
``ContextVar``. Code anywhere in the request (routes, the executor, adapters) can read it
and record what happened; the middleware turns it into response headers and the
access-log line when the response starts.
"""

import math
import time
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from typing import Literal

from gateway.auth.principal import Principal
from gateway.core.deadline import Deadline
from gateway.cost import format_usd
from gateway.domain import Usage

REQUEST_ID_HEADER = "x-request-id"
PROVIDER_HEADER = "x-gateway-provider"
MODEL_HEADER = "x-gateway-model"
ATTEMPTS_HEADER = "x-attempts"
FALLBACK_HEADER = "x-fallback-used"
COST_HEADER = "x-cost-usd"
CACHE_HEADER = "x-cache"
# Where a key stands against its limits. The plain names are for requests per minute;
# the ``-tokens`` ones for tokens per minute. Reset is whole seconds until full again.
RATE_LIMIT_HEADERS = ("x-ratelimit-limit", "x-ratelimit-remaining", "x-ratelimit-reset")


@dataclass(frozen=True, slots=True)
class RateLimitState:
    """A bucket as one request left it: its size, what is left, and until it is full."""

    limit: int
    remaining: int
    reset_after_s: float

    def headers(self, suffix: str = "") -> dict[str, str]:
        limit, remaining, reset = (name + suffix for name in RATE_LIMIT_HEADERS)
        return {
            limit: str(self.limit),
            remaining: str(max(0, self.remaining)),
            # Rounded up, like Retry-After: a client that waits this long finds it full.
            reset: str(max(0, math.ceil(self.reset_after_s))),
        }


@dataclass(frozen=True, slots=True)
class AttemptRecord:
    """One upstream attempt and what the gateway did next. The attempt trail in the access
    log is a list of these: enough to see "500, retried, 500, fell back, ok" at a glance."""

    provider: str
    model: str
    # "ok", "skipped" (breaker open: no call made), or the failure's ErrorCategory value.
    outcome: str
    duration_ms: float
    action: str | None = None  # after a failure: "retry", "fallback" or "fail"
    reason: str | None = None  # the failure's classification, e.g. "server_error"
    # Set when a limit overrode that classification: "attempts", "deadline", "budget",
    # "candidates".
    limit: str | None = None
    breaker: str | None = None  # the candidate's breaker state when the attempt began

    def log_entry(self) -> dict[str, str | float]:
        entry: dict[str, str | float] = {
            "provider": self.provider,
            "model": self.model,
            "outcome": self.outcome,
            "duration_ms": self.duration_ms,
        }
        if self.action is not None:
            entry["action"] = self.action
        if self.reason is not None:
            entry["reason"] = self.reason
        if self.limit is not None:
            entry["limit"] = self.limit
        if self.breaker is not None:
            entry["breaker"] = self.breaker
        return entry


LogValue = str | int | float | bool | list[dict[str, str | float]]


@dataclass(slots=True)
class RequestContext:
    """What the gateway did to serve one request.

    Deliberately mutable, unlike the domain types: it is filled in *while* the request is
    handled. It is safe because each request has its own instance, reachable only through
    its own task's ContextVar.

    It is one mutable object in the ContextVar, not several ContextVars set as we go:
    ``var.set()`` inside a copied context (a thread-pool dependency, a child task) is
    invisible to the middleware, but changes to a shared object are visible everywhere.
    """

    request_id: str
    # When the request arrived: a wall-clock time for records, and a monotonic one to
    # measure durations from (immune to the clock being adjusted meanwhile).
    received_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    started: float = field(default_factory=time.perf_counter, repr=False)
    # Who is calling; set by the ``authenticate`` dependency once the key checks out.
    principal: Principal | None = None
    provider: str | None = None  # the provider of the latest attempt
    model: str | None = None  # the provider model of the latest attempt
    attempts: int = 0
    fallback_used: bool = False
    # Streamed responses only: how the stream ended, for the access log. "completed",
    # "client_disconnected", or "upstream_error:<code>" (the error event sent).
    stream_outcome: str | None = None
    # Tokens used, for cost: the provider's count, or (usage_estimated) our estimate when
    # it never arrived, e.g. a stream that failed or was abandoned midway. None when no
    # answer was received at all.
    usage: Usage | None = None
    usage_estimated: bool = False
    # What the usage cost, in USD, at the price in force when the request was made (an
    # estimate when the usage is). None: no usage, or no price for the model that served.
    cost_usd: Decimal | None = None
    # Set once by the ``request_deadline`` dependency. On the context so that code deep
    # in the call path (the executor, an adapter) can ask how much time is left without
    # every function in between passing it along.
    deadline: Deadline | None = None
    # Every upstream attempt in order, appended by the executor as each one ends.
    attempt_log: list[AttemptRecord] = field(default_factory=list)
    # The caller's rate-limit buckets after this request; None when not checked (limits
    # off, Redis unreachable, or the request never got that far).
    request_limit: RateLimitState | None = None
    token_limit: RateLimitState | None = None
    # For a request refused by a limit, which one: "requests" or "tokens" per minute, or
    # the scope of the spending budget it didn't fit in ("key" or "tenant").
    rate_limited_by: Literal["requests", "tokens"] | None = None
    over_budget_of: str | None = None
    # What the response cache did ("HIT", "MISS", "BYPASS"), and for a bypass why; None
    # when the cache is off.
    cache: str | None = None
    cache_bypass: str | None = None
    # The model alias asked for, once the request is known to name one the caller may
    # use; with it, whether a stream was asked for. A request with an alias is one whose
    # usage is recorded.
    alias: str | None = None
    stream: bool = False
    # The error code the client was sent: in an error response, or in a stream's error
    # event (the status is then still 200).
    error_code: str | None = None
    # When the first byte of the response body was ready, since the request arrived.
    # Set for streams only: for them it is the time to first token the client sees.
    ttft_ms: float | None = None
    _first_candidate: tuple[str, str] | None = field(default=None, repr=False)

    def record_attempt(self, provider: str, model: str) -> None:
        """Call just before each upstream call, so a failed attempt is reported too.

        A fallback is any attempt at a different candidate than the first: another
        provider, or another model of the same provider. A retry of the same one isn't.
        """
        if self._first_candidate is None:
            self._first_candidate = (provider, model)
        elif (provider, model) != self._first_candidate:
            self.fallback_used = True
        self.attempts += 1
        self.provider = provider
        self.model = model

    def record_skip(self, provider: str, model: str) -> None:
        """A candidate passed over without a call (its circuit breaker is open).

        Not an attempt, but it was still the first choice when it comes first: whatever
        serves instead is a fallback.
        """
        if self._first_candidate is None:
            self._first_candidate = (provider, model)

    def record_usage(self, usage: Usage, *, estimated: bool, cost: Decimal | None = None) -> None:
        self.usage = usage
        self.usage_estimated = estimated
        self.cost_usd = cost

    def record_cache(self, status: str, bypass: str | None = None) -> None:
        self.cache = status
        self.cache_bypass = bypass

    def record_request(self, principal: Principal, alias: str, *, stream: bool) -> None:
        """The request names a model ``principal`` may use: its usage is recorded."""
        self.principal = principal
        self.alias = alias
        self.stream = stream

    def record_error(self, code: str) -> None:
        self.error_code = code

    def record_first_byte(self) -> None:
        if self.ttft_ms is None:
            self.ttft_ms = self.elapsed_ms()

    def elapsed_ms(self) -> float:
        """Milliseconds since the request arrived."""
        return round((time.perf_counter() - self.started) * 1000, 2)

    def response_headers(self) -> dict[str, str]:
        headers = {REQUEST_ID_HEADER: self.request_id}
        if self.attempts:  # nothing was called upstream: no gateway headers to report
            headers[ATTEMPTS_HEADER] = str(self.attempts)
            headers[FALLBACK_HEADER] = "true" if self.fallback_used else "false"
        if self.provider is not None:
            headers[PROVIDER_HEADER] = self.provider
        if self.model is not None:
            headers[MODEL_HEADER] = self.model
        # Known before the response starts only when it isn't streamed: a stream's cost
        # is in its final usage chunk and the log instead.
        if self.cost_usd is not None:
            headers[COST_HEADER] = format_usd(self.cost_usd)
        if self.cache is not None:
            headers[CACHE_HEADER] = self.cache
        if self.request_limit is not None:
            headers |= self.request_limit.headers()
        if self.token_limit is not None:
            headers |= self.token_limit.headers("-tokens")
        return headers

    def log_fields(self) -> dict[str, LogValue]:
        """Extra fields for the access-log line."""
        fields: dict[str, LogValue] = {}
        if self.principal is not None:
            # Ids and the public prefix only: enough to trace a request to its caller.
            fields["tenant_id"] = str(self.principal.tenant_id)
            fields["key_prefix"] = self.principal.key_prefix
        if self.cache is not None:
            fields["cache"] = self.cache
        if self.cache_bypass is not None:
            fields["cache_bypass"] = self.cache_bypass
        if not self.attempts:
            return fields
        fields |= {
            "provider": self.provider or "",
            "model": self.model or "",
            "attempts": self.attempts,
            "fallback_used": self.fallback_used,
        }
        if self.attempt_log:
            fields["attempt_log"] = [record.log_entry() for record in self.attempt_log]
        if self.deadline is not None:
            fields["deadline_s"] = self.deadline.budget_s
        if self.stream_outcome is not None:
            fields["stream_outcome"] = self.stream_outcome
        if self.usage is not None:
            fields["input_tokens"] = self.usage.input_tokens
            fields["output_tokens"] = self.usage.output_tokens
            fields["usage_estimated"] = self.usage_estimated
            if self.usage.cached_input_tokens:
                fields["cached_input_tokens"] = self.usage.cached_input_tokens
        if self.cost_usd is not None:
            fields["cost_usd"] = format_usd(self.cost_usd)
        return fields


# Each request runs in its own asyncio task, and every task gets its own copy of the
# context, so concurrent requests never see each other's RequestContext.
request_context_var: ContextVar[RequestContext | None] = ContextVar("request_context", default=None)


def current_request_context() -> RequestContext | None:
    return request_context_var.get()


def get_request_id() -> str | None:
    context = request_context_var.get()
    return None if context is None else context.request_id
