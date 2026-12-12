"""Per-request context that follows the request through every await.

``RequestContextMiddleware`` creates one ``RequestContext`` per request and puts it in a
``ContextVar``. Code anywhere in the request (routes, the executor, adapters) can read it
and record what happened; the middleware turns it into response headers and the
access-log line when the response starts.
"""

from contextvars import ContextVar
from dataclasses import dataclass, field

from gateway.core.deadline import Deadline
from gateway.domain import Usage

REQUEST_ID_HEADER = "x-request-id"
PROVIDER_HEADER = "x-gateway-provider"
MODEL_HEADER = "x-gateway-model"
ATTEMPTS_HEADER = "x-attempts"
FALLBACK_HEADER = "x-fallback-used"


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
    # Set once by the ``request_deadline`` dependency. On the context so that code deep
    # in the call path (the executor, an adapter) can ask how much time is left without
    # every function in between passing it along.
    deadline: Deadline | None = None
    _first_provider: str | None = field(default=None, repr=False)

    def record_attempt(self, provider: str, model: str) -> None:
        """Call just before each upstream call, so a failed attempt is reported too."""
        if self.attempts == 0:
            self._first_provider = provider
        elif provider != self._first_provider:
            self.fallback_used = True
        self.attempts += 1
        self.provider = provider
        self.model = model

    def record_usage(self, usage: Usage, *, estimated: bool) -> None:
        self.usage = usage
        self.usage_estimated = estimated

    def response_headers(self) -> dict[str, str]:
        headers = {REQUEST_ID_HEADER: self.request_id}
        if self.attempts:  # nothing was called upstream: no gateway headers to report
            headers[ATTEMPTS_HEADER] = str(self.attempts)
            headers[FALLBACK_HEADER] = "true" if self.fallback_used else "false"
        if self.provider is not None:
            headers[PROVIDER_HEADER] = self.provider
        if self.model is not None:
            headers[MODEL_HEADER] = self.model
        return headers

    def log_fields(self) -> dict[str, str | int | float | bool]:
        """Extra fields for the access-log line."""
        if not self.attempts:
            return {}
        fields: dict[str, str | int | float | bool] = {
            "provider": self.provider or "",
            "model": self.model or "",
            "attempts": self.attempts,
            "fallback_used": self.fallback_used,
        }
        if self.deadline is not None:
            fields["deadline_s"] = self.deadline.budget_s
        if self.stream_outcome is not None:
            fields["stream_outcome"] = self.stream_outcome
        if self.usage is not None:
            fields["input_tokens"] = self.usage.input_tokens
            fields["output_tokens"] = self.usage.output_tokens
            fields["usage_estimated"] = self.usage_estimated
        return fields


# Each request runs in its own asyncio task, and every task gets its own copy of the
# context, so concurrent requests never see each other's RequestContext.
request_context_var: ContextVar[RequestContext | None] = ContextVar("request_context", default=None)


def current_request_context() -> RequestContext | None:
    return request_context_var.get()


def get_request_id() -> str | None:
    context = request_context_var.get()
    return None if context is None else context.request_id
