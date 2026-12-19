"""OpenTelemetry tracing: one trace per request, with a span per upstream attempt.

    POST /v1/chat/completions                 (FastAPI instrumentation)
    ├── chat mock-small   attempt 1, server   (the executor)
    │   └── POST                              (httpx2 instrumentation)
    ├── chat mock-small   attempt 2, server, retry_reason=server_error
    │   └── POST
    └── chat gpt-x        attempt 3, ok
        └── POST

A trace answers what the metrics can't: for *this* request, what was tried, in what
order, and where the time went. The attempt span is ours because only the executor knows
an attempt's number, why it is a retry and which timeout ended it. Attribute names follow
OpenTelemetry's GenAI conventions where one exists, and start with ``gateway.`` where not.

Never in a span: prompts, answers, API keys or the caller's identity. Find a caller's
trace through the logs, which carry ``trace_id`` next to the key's prefix.

The trace context goes out to the providers as a ``traceparent`` header, which is only
two random ids. Baggage, the other header OpenTelemetry forwards by default, holds
whatever the client put in it, so it is neither read nor sent.

The provider belongs to one app (it isn't installed as the process-wide default), so
tests can give each app its own.
"""

from typing import TYPE_CHECKING, Final

from fastapi import FastAPI
from opentelemetry import propagate
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.instrumentation.httpx import HTTPX2ClientInstrumentor
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.sdk.trace.sampling import ParentBased, TraceIdRatioBased
from opentelemetry.trace import Span
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

from gateway import __version__
from gateway.core.context import RequestContext
from gateway.settings import TracingSettings

if TYPE_CHECKING:
    import httpx2

TRACER_NAME: Final = "gateway"

# Regexes searched for in the whole URL. Probes and scrapes would bury real traffic.
UNTRACED_URLS: Final = "/healthz$,/readyz$,/metrics$"


def create_tracer_provider(settings: TracingSettings, *, env: str) -> TracerProvider:
    """A provider that exports nothing yet: see ``start_export``."""
    return TracerProvider(
        # A caller that is already tracing decides for its own trace; otherwise we sample.
        sampler=ParentBased(TraceIdRatioBased(settings.sample_ratio)),
        resource=Resource.create(
            {
                "service.name": settings.service_name,
                "service.version": __version__,
                "deployment.environment.name": env,
            }
        ),
    )


def instrument_app(app: FastAPI, provider: TracerProvider) -> None:
    """A server span around every request but the probes. Call before the app starts: it
    wraps the middleware, so the request-context middleware runs inside the span."""
    propagate.set_global_textmap(TraceContextTextMapPropagator())
    FastAPIInstrumentor.instrument_app(
        app,
        tracer_provider=provider,
        excluded_urls=UNTRACED_URLS,
        # By default each ASGI message gets a span: for a stream, one per chunk.
        exclude_spans=["receive", "send"],
    )


def instrument_http_client(client: "httpx2.AsyncClient", provider: TracerProvider) -> None:
    """A client span around each upstream HTTP request, with the trace passed on."""
    HTTPX2ClientInstrumentor.instrument_client(client, tracer_provider=provider)


def start_export(provider: TracerProvider, settings: TracingSettings) -> None:
    """Send finished spans to the collector, in batches from a background thread. A
    collector that is down costs lost spans, never a slower request."""
    exporter = OTLPSpanExporter(endpoint=str(settings.endpoint), timeout=settings.export_timeout_s)
    provider.add_span_processor(BatchSpanProcessor(exporter))


def describe_request(span: Span, context: RequestContext) -> None:
    """Put what the gateway did for a request on its server span."""
    if not span.is_recording():
        return
    span.set_attribute("gateway.request_id", context.request_id)
    if context.alias is not None:
        span.set_attribute("gateway.alias", context.alias)
        span.set_attribute("gateway.stream", context.stream)
        span.set_attribute("gateway.attempts", context.attempts)
        span.set_attribute("gateway.fallback_used", context.fallback_used)
    if context.cache is not None:
        span.set_attribute("gateway.cache", context.cache.lower())
    if context.error_code is not None:
        span.set_attribute("gateway.error_code", context.error_code)
    if context.stream_outcome is not None:
        span.set_attribute("gateway.stream_outcome", context.stream_outcome)
