"""Gateway metadata headers, filled from the per-request RequestContext."""

import asyncio
import contextvars
import io
import json
import logging
from collections.abc import Iterator
from typing import Any

import httpx2
import pytest
from fastapi import Depends, FastAPI

from gateway.api.dependencies import get_providers, request_context
from gateway.core.context import RequestContext, current_request_context
from gateway.domain import ErrorCategory, ProviderError
from tests.fakes import FakeProvider

URL = "/v1/chat/completions"
CHAT = {"model": "fast", "messages": [{"role": "user", "content": "hi"}]}
GATEWAY_HEADERS = ("x-gateway-provider", "x-gateway-model", "x-attempts", "x-fallback-used")


@pytest.fixture
def fake(app: FastAPI) -> Iterator[FakeProvider]:
    provider = FakeProvider(name="mock")
    app.dependency_overrides[get_providers] = lambda: {"mock": provider}
    yield provider
    app.dependency_overrides.clear()


@pytest.fixture
def log_buffer(app: FastAPI) -> io.StringIO:
    [handler] = logging.getLogger().handlers
    assert isinstance(handler, logging.StreamHandler)
    buffer = io.StringIO()
    handler.setStream(buffer)
    return buffer


# --- RequestContext on its own ----------------------------------------------------------------


def test_no_attempt_reports_only_the_request_id() -> None:
    context = RequestContext(request_id="r1")

    assert context.response_headers() == {"x-request-id": "r1"}
    assert context.log_fields() == {}


def test_one_attempt() -> None:
    context = RequestContext(request_id="r1")

    context.record_attempt("openai", "gpt-4o-mini")

    assert context.response_headers() == {
        "x-request-id": "r1",
        "x-gateway-provider": "openai",
        "x-gateway-model": "gpt-4o-mini",
        "x-attempts": "1",
        "x-fallback-used": "false",
    }
    assert context.log_fields() == {
        "provider": "openai",
        "model": "gpt-4o-mini",
        "attempts": 1,
        "fallback_used": False,
    }


def test_retrying_the_same_provider_is_not_a_fallback() -> None:
    context = RequestContext(request_id="r1")

    context.record_attempt("openai", "gpt-4o-mini")
    context.record_attempt("openai", "gpt-4o-mini")

    assert context.attempts == 2
    assert context.fallback_used is False


def test_another_provider_is_a_fallback_and_the_latest_is_reported() -> None:
    context = RequestContext(request_id="r1")

    context.record_attempt("openai", "gpt-4o-mini")
    context.record_attempt("anthropic", "claude-haiku")
    context.record_attempt("openai", "gpt-4o-mini")  # back to the first: still a fallback

    headers = context.response_headers()
    assert headers["x-attempts"] == "3"
    assert headers["x-fallback-used"] == "true"
    assert headers["x-gateway-provider"] == "openai"


def test_another_model_of_the_same_provider_is_a_fallback() -> None:
    context = RequestContext(request_id="r1")

    context.record_attempt("mock", "mock-large")
    context.record_attempt("mock", "mock-small")

    assert context.fallback_used is True


def test_why_the_context_is_one_mutable_object() -> None:
    """Code running in a *copied* context (a thread-pool dependency, a child task) can't
    change what the original sees with ``var.set()``, but it can mutate a shared object."""
    var: contextvars.ContextVar[str] = contextvars.ContextVar("demo", default="unset")
    shared = RequestContext(request_id="r1")

    def in_a_copy() -> None:
        var.set("set in the copy")
        shared.record_attempt("mock", "m")

    contextvars.copy_context().run(in_a_copy)

    assert var.get() == "unset"  # the set() was lost
    assert shared.attempts == 1  # the mutation was not


async def test_dependency_needs_the_middleware() -> None:
    assert current_request_context() is None
    with pytest.raises(RuntimeError, match="RequestContextMiddleware"):
        await request_context()


# --- through the app ------------------------------------------------------------------------


async def test_success_headers(client: httpx2.AsyncClient, fake: FakeProvider) -> None:
    response = await client.post(URL, json=CHAT)

    assert response.status_code == 200
    assert response.headers["x-request-id"]
    assert response.headers["x-gateway-provider"] == "mock"
    assert response.headers["x-gateway-model"] == "mock-small"
    assert response.headers["x-attempts"] == "1"
    assert response.headers["x-fallback-used"] == "false"


async def test_failed_attempt_is_still_reported(
    client: httpx2.AsyncClient, fake: FakeProvider
) -> None:
    fake.error = ProviderError(ErrorCategory.SERVER, "down", provider="mock", status=503)

    response = await client.post(URL, json=CHAT)

    assert response.status_code == 502
    assert response.headers["x-gateway-provider"] == "mock"
    assert response.headers["x-attempts"] == "3"  # retried, all reported
    assert response.json()["error"]["request_id"] == response.headers["x-request-id"]


@pytest.mark.parametrize(
    ("method", "path", "payload"),
    [
        ("POST", URL, {"model": "fast", "messages": []}),  # rejected by the schema
        ("GET", "/healthz", None),
        ("GET", "/nope", None),
    ],
    ids=["invalid", "healthz", "404"],
)
async def test_no_gateway_headers_without_an_upstream_attempt(
    client: httpx2.AsyncClient,
    fake: FakeProvider,
    method: str,
    path: str,
    payload: dict[str, Any] | None,
) -> None:
    response = await client.request(method, path, json=payload)

    assert response.headers["x-request-id"]
    assert not any(name in response.headers for name in GATEWAY_HEADERS)
    assert fake.calls == []


async def test_unhandled_error_still_reports_the_attempt(
    app: FastAPI, client: httpx2.AsyncClient
) -> None:
    class Broken(FakeProvider):
        async def complete(self, *args: Any, **kwargs: Any) -> Any:
            raise ZeroDivisionError

    app.dependency_overrides[get_providers] = lambda: {"mock": Broken(name="mock")}

    response = await client.post(URL, json=CHAT)

    assert response.status_code == 500
    assert response.headers["x-attempts"] == "1"


async def test_a_thread_pool_dependency_can_record_too(
    app: FastAPI, client: httpx2.AsyncClient
) -> None:
    """A plain ``def`` dependency runs in a worker thread with a copy of the context."""

    def recorder(context: RequestContext = Depends(request_context)) -> None:  # noqa: B008
        context.record_attempt("threaded", "t-1")

    @app.get("/_test/threaded", dependencies=[Depends(recorder)])
    async def threaded() -> dict[str, str]:
        return {}

    response = await client.get("/_test/threaded")

    assert response.headers["x-gateway-provider"] == "threaded"


async def test_concurrent_requests_do_not_share_a_context(
    client: httpx2.AsyncClient, fake: FakeProvider
) -> None:
    fake.delay_s = 0.05  # both requests are in flight at once

    responses = await asyncio.gather(*(client.post(URL, json=CHAT) for _ in range(5)))

    assert [r.headers["x-attempts"] for r in responses] == ["1"] * 5
    assert len({r.headers["x-request-id"] for r in responses}) == 5


async def test_access_log_names_the_provider(
    client: httpx2.AsyncClient, fake: FakeProvider, log_buffer: io.StringIO
) -> None:
    response = await client.post(URL, json=CHAT)

    records = [json.loads(line) for line in log_buffer.getvalue().splitlines()]
    (access,) = [r for r in records if r["event"] == "request"]
    assert access["request_id"] == response.headers["x-request-id"]
    assert access["provider"] == "mock"
    assert access["model"] == "mock-small"
    assert access["attempts"] == 1
    assert access["fallback_used"] is False
