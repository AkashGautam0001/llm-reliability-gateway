"""Traces end to end: the gateway in front of real mock providers on sockets, its spans
kept in memory. A request's trace shows every attempt, why it was made and how it ended."""

import gzip
import io
import json
import logging
import threading
import time
from collections.abc import AsyncIterator, Iterator
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

import httpx2
import pytest
from fastapi import FastAPI
from opentelemetry import baggage, context
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanKind, StatusCode
from pydantic import AnyHttpUrl

from gateway.api.dependencies import get_providers, get_router
from gateway.main import create_app
from gateway.providers.mock import MockProvider
from gateway.resilience.breaker import BreakerRegistry
from gateway.routing import Router
from gateway.routing.config import BreakerConfig, parse_routing_config
from gateway.settings import MockProviderSettings, Settings, TracingSettings
from gateway.telemetry.tracing import create_tracer_provider, instrument_http_client
from tests.conftest import TEST_PRINCIPAL, skip_auth
from tests.fakes import FakeProvider, closed_port

URL = "/v1/chat/completions"
PROMPT = "a-very-secret-prompt"
CHAT: dict[str, Any] = {"model": "fast", "messages": [{"role": "user", "content": PROMPT}]}
STREAM = {**CHAT, "stream": True}
TIMEOUTS = {"connect_s": 0.5, "ttft_s": 0.8, "idle_s": 0.15, "total_s": 0.8}
MODELS = {"mock-small": {"capabilities": ["streaming"], "context_window": 16000}}
ROUTING = {
    "version": 1,
    "aliases": {
        "fast": {
            "candidates": [
                {"provider": "primary", "model": "mock-small", "timeouts": TIMEOUTS},
                {"provider": "backup", "model": "mock-small", "timeouts": TIMEOUTS},
            ]
        }
    },
    "models": {"primary": MODELS, "backup": MODELS},
    "retry": {"max_attempts": 3, "base_s": 0.01, "cap_s": 0.05},
}


class Spans:
    """The finished spans, found by what they are."""

    def __init__(self, exporter: InMemorySpanExporter) -> None:
        self.exporter = exporter

    def all(self) -> list[ReadableSpan]:
        return sorted(self.exporter.get_finished_spans(), key=lambda span: span.start_time or 0)

    @property
    def server(self) -> ReadableSpan:
        [span] = [span for span in self.all() if span.kind is SpanKind.SERVER]
        return span

    @property
    def attempts(self) -> list[ReadableSpan]:
        return [span for span in self.all() if span.name.startswith("chat ")]

    def children(self, parent: ReadableSpan) -> list[ReadableSpan]:
        return [
            span
            for span in self.all()
            if span.parent is not None and span.parent.span_id == parent.context.span_id
        ]


def attribute(span: ReadableSpan, name: str) -> Any:
    return (span.attributes or {}).get(name)


def capture_logs() -> io.StringIO:
    # Ours only: during a test, pytest adds handlers of its own.
    [handler] = [h for h in logging.getLogger().handlers if type(h) is logging.StreamHandler]
    buffer = io.StringIO()
    handler.setStream(buffer)
    return buffer


def outcomes(spans: Spans) -> list[tuple[Any, ...]]:
    """Each attempt's provider, number, outcome and retry reason, in order."""
    names = (
        "gen_ai.provider.name",
        "gateway.attempt.number",
        "gateway.attempt.outcome",
        "gateway.attempt.retry_reason",
    )
    return [tuple(attribute(span, name) for name in names) for span in spans.attempts]


@pytest.fixture
def settings() -> Settings:
    return Settings(_env_file=None, env="test", tracing=TracingSettings(enabled=True))


@pytest.fixture
def spans(monkeypatch: pytest.MonkeyPatch) -> Spans:
    """What the app exports, kept in memory instead of sent to a collector."""
    exporter = InMemorySpanExporter()
    monkeypatch.setattr(
        "gateway.main.start_export",
        lambda provider, _: provider.add_span_processor(SimpleSpanProcessor(exporter)),
    )
    return Spans(exporter)


@pytest.fixture
async def gateway(
    spans: Spans, app: FastAPI, live_url: str, backup_live_url: str
) -> AsyncIterator[httpx2.AsyncClient]:
    transport = httpx2.ASGITransport(app=app)
    async with (
        app.router.lifespan_context(app),
        httpx2.AsyncClient(transport=transport, base_url="http://testserver") as client,
    ):
        # The app's own, instrumented, HTTP client.
        urls = {"primary": live_url, "backup": backup_live_url}
        providers = {
            name: MockProvider(
                app.state.http_client,
                MockProviderSettings(base_url=AnyHttpUrl(f"{url}/v1")),
                name=name,
            )
            for name, url in urls.items()
        }
        router = Router(parse_routing_config(ROUTING))
        app.dependency_overrides[get_providers] = lambda: providers
        app.dependency_overrides[get_router] = lambda: router
        yield client


@pytest.fixture
def primary(live_url: str) -> Iterator[httpx2.Client]:
    with httpx2.Client(base_url=live_url) as admin:
        admin.delete("/_mock/faults")
        yield admin
        admin.delete("/_mock/faults")


def faults(admin: httpx2.Client, **config: Any) -> None:
    admin.put("/_mock/faults", json=config).raise_for_status()


async def test_a_failure_a_retry_and_a_fallback_are_one_tree(
    gateway: httpx2.AsyncClient, primary: httpx2.Client, spans: Spans
) -> None:
    faults(primary, error_rate=1.0, error_status=500)

    assert (await gateway.post(URL, json=CHAT)).status_code == 200

    assert outcomes(spans) == [
        ("primary", 1, "server", None),
        ("primary", 2, "server", "server_error"),
        ("backup", 3, "ok", None),
    ]
    assert spans.server.parent is None
    assert spans.children(spans.server) == spans.attempts
    for attempt in spans.attempts:
        [http] = spans.children(attempt)  # each attempt's one HTTP request
        assert http.kind is SpanKind.CLIENT
    assert len(spans.all()) == 1 + 3 + 3
    assert len({span.context.trace_id for span in spans.all()}) == 1
    statuses = [span.status.status_code for span in spans.attempts]
    assert statuses == [StatusCode.ERROR, StatusCode.ERROR, StatusCode.UNSET]
    served = spans.attempts[-1]
    assert attribute(served, "gen_ai.request.model") == "mock-small"
    assert attribute(served, "gateway.breaker.state") == "closed"
    assert attribute(served, "gen_ai.usage.output_tokens") > 0
    assert attribute(spans.server, "gateway.alias") == "fast"
    assert attribute(spans.server, "gateway.attempts") == 3
    assert attribute(spans.server, "gateway.fallback_used") is True


async def test_a_stream_is_one_attempt_span_until_its_last_chunk(
    gateway: httpx2.AsyncClient, primary: httpx2.Client, spans: Spans
) -> None:
    faults(primary, chunk_delay_ms=20)

    assert (await gateway.post(URL, json=STREAM)).text.endswith("data: [DONE]\n\n")

    [attempt] = spans.attempts
    [first_chunk] = attempt.events
    assert first_chunk.name == "first_chunk"
    assert attempt.end_time is not None
    assert attempt.end_time - first_chunk.timestamp > 20_000_000  # ns: the chunks after it
    assert attribute(attempt, "gen_ai.usage.output_tokens") > 0
    assert attribute(spans.server, "gateway.stream_outcome") == "completed"
    assert len(spans.all()) == 3  # no span per chunk


async def test_a_stream_cut_midway_is_a_failed_attempt(
    gateway: httpx2.AsyncClient, primary: httpx2.Client, spans: Spans
) -> None:
    faults(primary, cut_after_chunks=2)

    assert (await gateway.post(URL, json=STREAM)).status_code == 200

    [attempt] = spans.attempts
    assert attempt.status.status_code is StatusCode.ERROR
    assert attribute(attempt, "error.type") == "connection"
    assert attribute(spans.server, "gateway.error_code") == "upstream_error"


@pytest.mark.parametrize(
    ("body", "config", "limit"),
    [
        (CHAT, {"error_rate": 1.0, "failure": "hang"}, "total"),
        (STREAM, {"ttft_ms": 3000}, "ttft"),
        (STREAM, {"chunk_delay_ms": 350}, "idle"),
    ],
)
async def test_a_timeout_names_the_limit_that_was_hit(
    gateway: httpx2.AsyncClient,
    primary: httpx2.Client,
    spans: Spans,
    body: dict[str, Any],
    config: dict[str, Any],
    limit: str,
) -> None:
    faults(primary, **config)

    await gateway.post(URL, json=body)

    failed = spans.attempts[0]
    assert attribute(failed, "gateway.attempt.outcome") == "timeout"
    assert attribute(failed, "gateway.timeout") == limit


async def test_the_request_deadline_is_named_as_the_limit(
    gateway: httpx2.AsyncClient, primary: httpx2.Client, spans: Spans
) -> None:
    faults(primary, error_rate=1.0, failure="hang")

    await gateway.post(URL, json=CHAT, headers={"x-request-deadline": "0.1"})

    assert attribute(spans.attempts[0], "gateway.timeout") == "deadline"


async def test_a_candidate_skipped_for_an_open_breaker_is_an_event_not_a_span(
    app: FastAPI, gateway: httpx2.AsyncClient, primary: httpx2.Client, spans: Spans
) -> None:
    breakers = BreakerRegistry(
        BreakerConfig(window=2, min_calls=2, failure_rate=0.5, cooldown_s=60)
    )
    manager = app.state.config_manager
    manager.current = replace(manager.current, breakers=breakers)
    faults(primary, error_rate=1.0)
    await gateway.post(URL, json=CHAT)  # its two failures open the breaker
    spans.exporter.clear()

    await gateway.post(URL, json=CHAT)

    assert outcomes(spans) == [("backup", 1, "ok", None)]
    [skip] = spans.server.events
    assert skip.name == "candidate_skipped"
    assert dict(skip.attributes or {}) == {
        "gen_ai.provider.name": "primary",
        "gen_ai.request.model": "mock-small",
        "gateway.skip.reason": "breaker_open",
    }


async def test_log_lines_carry_the_trace_id(
    gateway: httpx2.AsyncClient, primary: httpx2.Client, spans: Spans
) -> None:
    faults(primary, error_rate=1.0)
    buffer = capture_logs()

    await gateway.post(URL, json=CHAT)

    records = [json.loads(line) for line in buffer.getvalue().splitlines()]
    ours = [r for r in records if r["logger"] in ("gateway.access", "gateway.executor")]
    assert {r["event"] for r in ours} == {"request", "attempt_failed"}
    assert {r["trace_id"] for r in ours} == {f"{spans.server.context.trace_id:032x}"}


async def test_a_callers_trace_is_continued(gateway: httpx2.AsyncClient, spans: Spans) -> None:
    trace_id, span_id = "0af7651916cd43dd8448eb211c80319c", "b7ad6b7169203331"

    await gateway.post(URL, json=CHAT, headers={"traceparent": f"00-{trace_id}-{span_id}-01"})

    parent = spans.server.parent
    assert parent is not None
    assert (f"{parent.trace_id:032x}", f"{parent.span_id:016x}") == (trace_id, span_id)


async def test_spans_hold_no_prompt_answer_or_caller(
    gateway: httpx2.AsyncClient, primary: httpx2.Client, spans: Spans
) -> None:
    answer = (await gateway.post(URL, json=CHAT, headers={"authorization": "Bearer gw_x"})).json()
    faults(primary, error_rate=1.0, error_status=400)
    await gateway.post(URL, json=CHAT)

    exported = "".join(span.to_json() for span in spans.all())

    content = answer["choices"][0]["message"]["content"]
    for secret in (PROMPT, content, "gw_x", TEST_PRINCIPAL.tenant_name, TEST_PRINCIPAL.key_prefix):
        assert secret not in exported


async def test_probes_are_not_traced(gateway: httpx2.AsyncClient, spans: Spans) -> None:
    for path in ("/healthz", "/readyz", "/metrics"):
        await gateway.get(path)

    assert spans.all() == []


async def test_the_trace_goes_to_the_provider_but_baggage_does_not(
    app: FastAPI,  # building it sets what is passed on
) -> None:
    seen: list[httpx2.Request] = []

    def upstream(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        return httpx2.Response(200)

    provider = app.state.tracer_provider
    token = context.attach(baggage.set_baggage("customer", "jane"))
    try:
        async with httpx2.AsyncClient(transport=httpx2.MockTransport(upstream)) as client:
            instrument_http_client(client, provider)
            with app.state.tracer.start_as_current_span("request") as span:
                await client.get("http://provider.test/")
    finally:
        context.detach(token)

    [request] = seen
    assert f"{span.get_span_context().trace_id:032x}" in request.headers["traceparent"]
    assert "baggage" not in request.headers


async def test_without_tracing_nothing_is_added(client_without_tracing: httpx2.AsyncClient) -> None:
    buffer = capture_logs()

    assert (await client_without_tracing.post(URL, json=CHAT)).status_code == 200

    assert "trace_id" not in buffer.getvalue()


@pytest.fixture
async def client_without_tracing() -> AsyncIterator[httpx2.AsyncClient]:
    app = skip_auth(create_app(Settings(_env_file=None, env="test")))
    app.dependency_overrides[get_providers] = lambda: {"mock": FakeProvider(name="mock")}
    async with (
        app.router.lifespan_context(app),
        httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=app), base_url="http://testserver"
        ) as client,
    ):
        assert app.state.tracer_provider is None
        yield client


def test_none_are_sampled_at_a_ratio_of_0() -> None:
    provider = create_tracer_provider(TracingSettings(enabled=True, sample_ratio=0), env="test")

    assert not provider.get_tracer("t").start_span("s").is_recording()


# --- exporting --------------------------------------------------------------------------------


async def serve_one_request(endpoint: str) -> int:
    """One request through an app that exports to ``endpoint``, shut down after it."""
    tracing = TracingSettings(enabled=True, endpoint=AnyHttpUrl(endpoint), export_timeout_s=1)
    app = skip_auth(create_app(Settings(_env_file=None, env="test", tracing=tracing)))
    app.dependency_overrides[get_providers] = lambda: {"mock": FakeProvider(name="mock")}
    async with (
        app.router.lifespan_context(app),
        httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=app), base_url="http://testserver"
        ) as client,
    ):
        return (await client.post(URL, json=CHAT)).status_code


async def test_shutdown_sends_the_spans_still_buffered() -> None:
    received: list[ExportTraceServiceRequest] = []

    class Collector(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = self.rfile.read(int(self.headers["content-length"]))
            if self.headers.get("content-encoding") == "gzip":
                body = gzip.decompress(body)
            received.append(ExportTraceServiceRequest.FromString(body))
            self.send_response(200)
            self.end_headers()

        def log_message(self, *_: object) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), Collector)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        status = await serve_one_request(f"http://127.0.0.1:{server.server_port}/v1/traces")
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    assert status == 200
    [resource] = [spans for request in received for spans in request.resource_spans]
    names = {a.key: a.value.string_value for a in resource.resource.attributes}
    assert names["service.name"] == "llm-gateway"
    assert names["deployment.environment.name"] == "test"
    exported = [span.name for scope in resource.scope_spans for span in scope.spans]
    assert sorted(exported) == ["POST /v1/chat/completions", "chat mock-small"]


async def test_a_collector_that_is_down_costs_spans_not_requests() -> None:
    started = time.monotonic()

    status = await serve_one_request(f"http://127.0.0.1:{closed_port()}/v1/traces")

    assert status == 200
    assert time.monotonic() - started < 8
