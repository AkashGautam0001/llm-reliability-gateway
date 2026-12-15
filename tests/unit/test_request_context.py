import io
import json
import logging
from typing import Any

import httpx2
import pytest
from fastapi import FastAPI

from gateway.api.middleware import RequestContextMiddleware
from gateway.core.context import AttemptRecord, RateLimitState, RequestContext, get_request_id
from gateway.core.logging import REDACTED, get_logger
from gateway.main import create_app
from gateway.settings import Settings

log = get_logger("gateway.test")


@pytest.fixture
def log_buffer() -> io.StringIO:
    return io.StringIO()


@pytest.fixture
def app(settings: Settings, log_buffer: io.StringIO) -> FastAPI:
    app = create_app(settings)
    # pytest swaps sys.stdout between fixture setup and the test body, so point the
    # handler create_app installed at a buffer this test owns.
    [handler] = logging.getLogger().handlers
    assert isinstance(handler, logging.StreamHandler)
    handler.setStream(log_buffer)

    @app.get("/whoami")
    async def whoami() -> dict[str, str | None]:
        log.info("inside handler")
        return {"request_id": get_request_id()}

    @app.get("/leaky")
    async def leaky() -> dict[str, str]:
        log.info(
            "calling upstream",
            api_key="sk-planted-secret",
            headers={"Authorization": "Bearer sk-planted-secret"},
        )
        return {"ok": "yes"}

    @app.get("/boom")
    async def boom() -> None:
        raise RuntimeError("boom")

    return app


def records(log_buffer: io.StringIO) -> list[dict[str, Any]]:
    return [json.loads(line) for line in log_buffer.getvalue().splitlines() if line]


def access_lines(log_buffer: io.StringIO) -> list[dict[str, Any]]:
    return [r for r in records(log_buffer) if r["logger"] == "gateway.access"]


async def test_generates_a_request_id_when_none_is_sent(client: httpx2.AsyncClient) -> None:
    response = await client.get("/healthz")

    request_id = response.headers["x-request-id"]
    assert len(request_id) == 32
    assert int(request_id, 16) >= 0  # hex


async def test_propagates_a_valid_incoming_request_id(client: httpx2.AsyncClient) -> None:
    response = await client.get("/whoami", headers={"X-Request-Id": "client-id-123"})

    assert response.headers["x-request-id"] == "client-id-123"
    assert response.json() == {"request_id": "client-id-123"}


@pytest.mark.parametrize("bad", ["has space", "new\nline", "x" * 129, ""])
async def test_replaces_an_unsafe_incoming_request_id(client: httpx2.AsyncClient, bad: str) -> None:
    response = await client.get("/healthz", headers={"X-Request-Id": bad})

    assert response.headers["x-request-id"] != bad
    assert len(response.headers["x-request-id"]) == 32


async def test_one_access_line_per_request(
    client: httpx2.AsyncClient, log_buffer: io.StringIO
) -> None:
    response = await client.get("/healthz?token=should-not-be-logged")

    [line] = access_lines(log_buffer)
    assert line["event"] == "request"
    assert line["level"] == "info"
    assert line["request_id"] == response.headers["x-request-id"]
    assert line["method"] == "GET"
    assert line["path"] == "/healthz"
    assert line["status"] == 200
    assert isinstance(line["latency_ms"], float)
    assert "should-not-be-logged" not in log_buffer.getvalue()


async def test_handler_logs_carry_the_request_id(
    client: httpx2.AsyncClient, log_buffer: io.StringIO
) -> None:
    response = await client.get("/whoami")

    request_ids = {r["request_id"] for r in records(log_buffer)}
    assert request_ids == {response.headers["x-request-id"]}


async def test_planted_secret_never_reaches_the_logs(
    client: httpx2.AsyncClient, log_buffer: io.StringIO
) -> None:
    await client.get("/leaky", headers={"Authorization": "Bearer sk-planted-secret"})

    output = log_buffer.getvalue()
    assert "sk-planted-secret" not in output
    [upstream] = [json.loads(line) for line in output.splitlines() if "calling upstream" in line]
    assert upstream["api_key"] == REDACTED
    assert upstream["headers"]["Authorization"] == REDACTED


async def test_unhandled_error_is_logged_as_500(
    client: httpx2.AsyncClient, log_buffer: io.StringIO
) -> None:
    response = await client.get("/boom")

    assert response.status_code == 500
    [line] = access_lines(log_buffer)
    assert line["status"] == 500
    assert line["level"] == "error"
    assert line["request_id"] == response.headers["x-request-id"]


async def test_context_is_cleared_after_the_request(client: httpx2.AsyncClient) -> None:
    await client.get("/whoami")

    assert get_request_id() is None


async def test_non_http_scopes_pass_straight_through() -> None:
    seen: list[str] = []

    async def inner(scope: Any, receive: Any, send: Any) -> None:
        seen.append(scope["type"])

    middleware = RequestContextMiddleware(inner)
    await middleware({"type": "lifespan"}, None, None)  # type: ignore[arg-type]

    assert seen == ["lifespan"]


def test_an_attempt_log_entry_holds_only_what_is_known() -> None:
    bare = AttemptRecord(provider="p", model="m", outcome="ok", duration_ms=1.5)
    assert bare.log_entry() == {"provider": "p", "model": "m", "outcome": "ok", "duration_ms": 1.5}

    full = AttemptRecord("p", "m", "server", 2.0, "retry", "server_error", "attempts", "closed")
    assert full.log_entry() == {
        "provider": "p",
        "model": "m",
        "outcome": "server",
        "duration_ms": 2.0,
        "action": "retry",
        "reason": "server_error",
        "limit": "attempts",
        "breaker": "closed",
    }


def test_a_skipped_first_choice_makes_the_next_attempt_a_fallback() -> None:
    context = RequestContext(request_id="r")
    context.record_skip("primary", "m")
    context.record_skip("other", "m")  # only the first choice counts
    context.record_attempt("backup", "m")

    assert (context.attempts, context.fallback_used) == (1, True)


# --- rate-limit headers -----------------------------------------------------------------------


def test_without_rate_limit_state_there_are_no_rate_limit_headers() -> None:
    headers = RequestContext(request_id="r").response_headers()

    assert not any(name.startswith("x-ratelimit") for name in headers)


def test_rate_limit_headers_for_requests_and_tokens() -> None:
    context = RequestContext(
        request_id="r",
        request_limit=RateLimitState(limit=60, remaining=59, reset_after_s=1.0),
        token_limit=RateLimitState(limit=1000, remaining=-150, reset_after_s=69.2),
    )

    headers = context.response_headers()

    assert headers["x-ratelimit-limit"] == "60"
    assert headers["x-ratelimit-remaining"] == "59"
    assert headers["x-ratelimit-reset"] == "1"
    assert headers["x-ratelimit-limit-tokens"] == "1000"
    assert headers["x-ratelimit-remaining-tokens"] == "0"  # in debt: none left, not negative
    assert headers["x-ratelimit-reset-tokens"] == "70"  # rounded up, never early
