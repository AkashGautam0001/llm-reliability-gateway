"""Input limits: oversized bodies get 413, unreasonable requests get 400 with a specific code."""

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx2
import pytest
from fastapi import FastAPI
from starlette.types import Message, Receive, Scope, Send

from gateway.api.limits import BodySizeLimitMiddleware, LimitedChatRequest, content_chars
from gateway.main import create_app
from gateway.schemas.chat import ChatCompletionRequest
from gateway.settings import LimitsSettings, Settings

LIMITS = LimitsSettings(
    max_body_bytes=2048, max_messages=3, max_content_chars=100, max_output_tokens=50
)


@pytest.fixture
def settings() -> Settings:
    return Settings(_env_file=None, env="test", limits=LIMITS)


@pytest.fixture
def calls() -> list[int]:
    """How many times the test route ran: proves a rejected request did no work."""
    return []


@pytest.fixture
def app(settings: Settings, calls: list[int]) -> FastAPI:
    # A stand-in route that uses the same limits dependency as the real chat route.
    app = create_app(settings)

    @app.post("/_test/chat")
    async def chat(body: LimitedChatRequest) -> dict[str, int]:
        calls.append(1)
        return {"messages": len(body.messages)}

    return app


def user(content: Any) -> dict[str, Any]:
    return {"role": "user", "content": content}


def chat(*messages: dict[str, Any], **extra: Any) -> dict[str, Any]:
    return {"model": "fast", "messages": list(messages) or [user("hi")], **extra}


TOOL_TURN: list[dict[str, Any]] = [
    user("weather?"),
    {
        "role": "assistant",
        "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "w", "arguments": "x" * 95}}
        ],
    },
]


# --- the matrix --------------------------------------------------------------------------

MATRIX = [
    pytest.param(chat(), 200, None, id="ok"),
    pytest.param(
        chat(user("a"), user("b"), user("x" * 98), max_tokens=50),
        200,
        None,
        id="everything-exactly-at-the-limit",
    ),
    pytest.param(
        chat(user("a"), user("b"), user("c"), user("d")), 400, "too_many_messages", id="messages"
    ),
    pytest.param(chat(user("x" * 101)), 400, "content_too_long", id="one-long-message"),
    pytest.param(
        chat(user("x" * 40), user("x" * 40), user("x" * 40)),
        400,
        "content_too_long",
        id="text-spread-over-messages",
    ),
    pytest.param(
        chat(user([{"type": "text", "text": "x" * 101}])),
        400,
        "content_too_long",
        id="text-in-content-parts",
    ),
    pytest.param(chat(*TOOL_TURN), 400, "content_too_long", id="tool-call-arguments"),
    pytest.param(chat(max_tokens=51), 400, "max_tokens_too_large", id="max_tokens"),
    pytest.param(
        chat(max_completion_tokens=51), 400, "max_tokens_too_large", id="max_completion_tokens"
    ),
    pytest.param(chat(temperature=9), 400, "invalid_request", id="schema-runs-first"),
    pytest.param(
        chat(user("x" * 3000)), 413, "request_too_large", id="body-over-limit-with-length"
    ),
]


@pytest.mark.parametrize(("payload", "status", "code"), MATRIX)
async def test_limit_matrix(
    client: httpx2.AsyncClient,
    calls: list[int],
    payload: dict[str, Any],
    status: int,
    code: str | None,
) -> None:
    response = await client.post("/_test/chat", json=payload)

    assert response.status_code == status
    assert "x-request-id" in response.headers
    if code is None:
        assert calls == [1]
        return
    error = response.json()["error"]
    assert error["code"] == code
    assert error["type"] == "invalid_request_error"
    assert error["retryable"] is False
    assert error["request_id"] == response.headers["x-request-id"]
    assert calls == []


async def test_messages_say_what_the_limit_is(client: httpx2.AsyncClient) -> None:
    response = await client.post("/_test/chat", json=chat(max_tokens=51))

    assert response.json()["error"]["message"] == (
        "The request asks for up to 51 output tokens; the limit is 50."
    )


async def test_chunked_body_over_limit_is_cut_off(
    client: httpx2.AsyncClient, calls: list[int]
) -> None:
    """No Content-Length (chunked upload): the middleware counts bytes as they arrive."""

    async def body() -> AsyncIterator[bytes]:
        for _ in range(10):
            yield b"x" * 1000

    response = await client.post("/_test/chat", content=body())

    assert response.status_code == 413
    assert response.json()["error"]["code"] == "request_too_large"
    assert calls == []


async def test_chunked_body_under_limit_passes(
    client: httpx2.AsyncClient, calls: list[int]
) -> None:
    payload = json.dumps(chat()).encode()

    async def body() -> AsyncIterator[bytes]:
        yield payload[:10]
        yield payload[10:]

    response = await client.post(
        "/_test/chat", content=body(), headers={"content-type": "application/json"}
    )

    assert response.status_code == 200
    assert calls == [1]


async def test_limits_do_not_touch_other_routes(client: httpx2.AsyncClient) -> None:
    response = await client.get("/healthz")

    assert response.status_code == 200


# --- the middleware on its own -------------------------------------------------------------


async def test_declared_length_over_limit_never_reaches_the_app() -> None:
    reached: list[Scope] = []

    async def inner(scope: Scope, receive: Receive, send: Send) -> None:
        reached.append(scope)

    sent: list[Message] = []

    async def receive() -> Message:  # pragma: no cover - must never be called
        raise AssertionError

    async def send(message: Message) -> None:
        sent.append(message)

    scope: Scope = {
        "type": "http",
        "method": "POST",
        "path": "/",
        "headers": [(b"content-length", b"11")],
    }
    await BodySizeLimitMiddleware(inner, max_bytes=10)(scope, receive, send)

    assert reached == []
    assert sent[0]["status"] == 413


@pytest.mark.parametrize("length", [b"abc", b"-5", b""])
async def test_malformed_content_length_falls_back_to_counting(length: bytes) -> None:
    async def inner(scope: Scope, receive: Receive, send: Send) -> None:
        await receive()

    async def receive() -> Message:
        return {"type": "http.request", "body": b"x" * 11, "more_body": False}

    async def send(message: Message) -> None:  # pragma: no cover - nothing is sent
        raise AssertionError

    scope: Scope = {"type": "http", "headers": [(b"content-length", length)]}

    with pytest.raises(Exception, match="413"):
        await BodySizeLimitMiddleware(inner, max_bytes=10)(scope, receive, send)


async def test_non_http_scopes_pass_through() -> None:
    seen: list[str] = []

    async def inner(scope: Scope, receive: Receive, send: Send) -> None:
        seen.append(scope["type"])

    async def receive() -> Message:  # pragma: no cover
        raise AssertionError

    async def send(message: Message) -> None:  # pragma: no cover
        raise AssertionError

    await BodySizeLimitMiddleware(inner, max_bytes=1)({"type": "lifespan"}, receive, send)

    assert seen == ["lifespan"]


# --- counting ----------------------------------------------------------------------------


def test_content_chars_counts_text_and_tool_arguments_but_not_images() -> None:
    request = ChatCompletionRequest.model_validate(
        chat(
            {"role": "system", "content": "abc"},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "de"},
                    {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
                ],
            },
            *TOOL_TURN,
            {"role": "tool", "tool_call_id": "c1", "content": "sunny"},
        )
    )

    assert content_chars(request) == 3 + 2 + len("weather?") + 95 + 5


def test_limits_come_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GATEWAY_LIMITS__MAX_MESSAGES", "7")

    settings = Settings(_env_file=None)

    assert settings.limits.max_messages == 7
    assert settings.limits.max_body_bytes == 4 * 1024 * 1024


async def test_disconnect_messages_pass_through_uncounted() -> None:
    got: list[Message] = []

    async def inner(scope: Scope, receive: Receive, send: Send) -> None:
        got.append(await receive())

    async def receive() -> Message:
        return {"type": "http.disconnect"}

    async def send(message: Message) -> None:  # pragma: no cover
        raise AssertionError

    await BodySizeLimitMiddleware(inner, max_bytes=1)(
        {"type": "http", "headers": []}, receive, send
    )

    assert got == [{"type": "http.disconnect"}]
