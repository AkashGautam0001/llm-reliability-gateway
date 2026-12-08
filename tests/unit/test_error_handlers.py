import io
import json
import logging
from typing import Any

import httpx2
import pytest
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from gateway.core.errors import BudgetExceededError, RateLimitedError
from gateway.main import create_app
from gateway.settings import Settings


class Payload(BaseModel):
    model: str
    max_tokens: int


@pytest.fixture
def log_buffer() -> io.StringIO:
    return io.StringIO()


@pytest.fixture
def app(settings: Settings, log_buffer: io.StringIO) -> FastAPI:
    app = create_app(settings)
    [handler] = logging.getLogger().handlers
    assert isinstance(handler, logging.StreamHandler)
    handler.setStream(log_buffer)

    @app.get("/rate-limited")
    async def rate_limited() -> None:
        raise RateLimitedError("Slow down.", retry_after_s=2.5)

    @app.get("/budget")
    async def budget() -> None:
        raise BudgetExceededError

    @app.post("/validate")
    async def validate(payload: Payload) -> Payload:
        return payload

    @app.get("/teapot")
    async def teapot() -> None:
        raise HTTPException(status_code=418)

    @app.get("/http-500")
    async def http_500() -> None:
        raise HTTPException(status_code=500, detail="internal detail")

    @app.get("/crash")
    async def crash() -> None:
        raise RuntimeError("database password is hunter2")

    @app.get("/broken-stream")
    async def broken_stream() -> StreamingResponse:
        async def chunks() -> Any:
            yield b"first chunk"
            raise RuntimeError("stream broke")

        return StreamingResponse(chunks())

    return app


def assert_envelope(
    response: httpx2.Response, *, status: int, error_type: str, code: str, retryable: bool
) -> dict[str, Any]:
    assert response.status_code == status
    assert response.headers["content-type"] == "application/json"
    error: dict[str, Any] = response.json()["error"]
    assert set(error) == {"type", "code", "message", "request_id", "retryable"}
    assert error["type"] == error_type
    assert error["code"] == code
    assert error["retryable"] is retryable
    assert error["request_id"] == response.headers["x-request-id"]
    return error


def log_records(log_buffer: io.StringIO) -> list[dict[str, Any]]:
    return [json.loads(line) for line in log_buffer.getvalue().splitlines() if line]


async def test_gateway_error(client: httpx2.AsyncClient) -> None:
    response = await client.get("/rate-limited")

    error = assert_envelope(
        response, status=429, error_type="rate_limit_error", code="rate_limited", retryable=True
    )
    assert error["message"] == "Slow down."
    assert response.headers["retry-after"] == "3"


async def test_gateway_error_subclass_uses_its_own_code(client: httpx2.AsyncClient) -> None:
    response = await client.get("/budget")

    assert_envelope(
        response, status=429, error_type="rate_limit_error", code="budget_exceeded", retryable=False
    )
    assert "retry-after" not in response.headers


async def test_access_line_names_the_error_code(
    client: httpx2.AsyncClient, log_buffer: io.StringIO
) -> None:
    await client.get("/budget")

    [access] = [r for r in log_records(log_buffer) if r["logger"] == "gateway.access"]
    assert access["status"] == 429
    assert access["error_code"] == "budget_exceeded"


async def test_validation_error_is_400_and_names_the_fields(client: httpx2.AsyncClient) -> None:
    response = await client.post("/validate", json={"max_tokens": "sk-planted-secret"})

    error = assert_envelope(
        response,
        status=400,
        error_type="invalid_request_error",
        code="invalid_request",
        retryable=False,
    )
    assert "body.model" in error["message"]
    assert "body.max_tokens" in error["message"]
    assert "sk-planted-secret" not in response.text


async def test_malformed_json_is_400(client: httpx2.AsyncClient) -> None:
    response = await client.post(
        "/validate", content=b"{not json", headers={"content-type": "application/json"}
    )

    assert_envelope(
        response,
        status=400,
        error_type="invalid_request_error",
        code="invalid_request",
        retryable=False,
    )


async def test_unknown_route_is_404(client: httpx2.AsyncClient) -> None:
    response = await client.get("/no-such-route")

    assert_envelope(
        response, status=404, error_type="not_found_error", code="not_found", retryable=False
    )


async def test_wrong_method_is_405_with_allow_header(client: httpx2.AsyncClient) -> None:
    response = await client.delete("/healthz")

    assert_envelope(
        response,
        status=405,
        error_type="invalid_request_error",
        code="method_not_allowed",
        retryable=False,
    )
    assert response.headers["allow"] == "GET"


async def test_unmapped_4xx_http_exception_becomes_invalid_request(
    client: httpx2.AsyncClient,
) -> None:
    response = await client.get("/teapot")

    assert_envelope(
        response,
        status=400,
        error_type="invalid_request_error",
        code="invalid_request",
        retryable=False,
    )


async def test_5xx_http_exception_hides_its_detail(client: httpx2.AsyncClient) -> None:
    response = await client.get("/http-500")

    assert_envelope(
        response, status=500, error_type="api_error", code="internal_error", retryable=False
    )
    assert "internal detail" not in response.text


async def test_unhandled_exception_is_500_without_leaking(
    client: httpx2.AsyncClient, log_buffer: io.StringIO
) -> None:
    response = await client.get("/crash")

    error = assert_envelope(
        response, status=500, error_type="api_error", code="internal_error", retryable=False
    )
    assert error["message"] == "Internal server error."
    assert "hunter2" not in response.text
    assert "Traceback" not in response.text
    assert "RuntimeError" not in response.text

    [logged] = [r for r in log_records(log_buffer) if r["event"] == "unhandled_error"]
    assert logged["request_id"] == response.headers["x-request-id"]
    assert logged["exception"][0]["exc_type"] == "RuntimeError"


async def test_exception_after_streaming_started_is_not_masked(
    client: httpx2.AsyncClient, log_buffer: io.StringIO
) -> None:
    with pytest.raises(RuntimeError, match="stream broke"):
        await client.get("/broken-stream")

    assert any(r["event"] == "unhandled_error" for r in log_records(log_buffer))
