"""Defensive input limits: refuse oversized or unreasonable requests before doing any work.

Two layers, because each sees the request at a different stage:

* ``BodySizeLimitMiddleware`` (ASGI) sees raw bytes, before anything parses them. A
  100 MB body must never reach ``json.loads``: parsing it is itself the attack.
* ``LimitedChatRequest`` (a FastAPI dependency) sees the parsed, validated request,
  so it can count messages, characters and the requested output tokens.
"""

from typing import Annotated

from fastapi import Depends
from starlette.datastructures import Headers
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from gateway.api.dependencies import SettingsDep
from gateway.api.errors import error_response
from gateway.core.errors import (
    ContentTooLongError,
    MaxTokensTooLargeError,
    RequestTooLargeError,
    TooManyMessagesError,
)
from gateway.schemas.chat import ChatCompletionRequest
from gateway.schemas.messages import AssistantMessage, text_of
from gateway.settings import LimitsSettings

# --- raw body size -------------------------------------------------------------------------


class _BodyTooLarge(StarletteHTTPException):
    """Raised from ``receive`` when a body without Content-Length grows past the limit.

    It must be an HTTPException: FastAPI turns any other exception raised while it reads
    the body into a generic 400. Our handler maps status 413 to ``RequestTooLargeError``.
    """

    def __init__(self) -> None:
        super().__init__(status_code=413)


def _declared_length(scope: Scope) -> int | None:
    value = Headers(scope=scope).get("content-length")
    if value is None or not value.isdigit():
        return None  # absent (chunked) or malformed: fall back to counting bytes
    return int(value)


class BodySizeLimitMiddleware:
    """413 for request bodies over ``max_bytes``.

    Honest clients send Content-Length, so most oversized requests are refused before
    the app runs or a byte of the body is read. A chunked body has no length up front,
    so its bytes are counted as they arrive and the read is aborted once over the limit.
    """

    def __init__(self, app: ASGIApp, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        declared = _declared_length(scope)
        if declared is not None and declared > self.max_bytes:
            await error_response(RequestTooLargeError())(scope, receive, send)
            return

        received = 0

        async def receive_with_limit() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_bytes:
                    raise _BodyTooLarge
            return message

        await self.app(scope, receive_with_limit, send)


# --- content limits on the parsed request ----------------------------------------------------


def content_chars(request: ChatCompletionRequest) -> int:
    """Characters of text in all messages, including tool-call arguments."""
    total = 0
    for message in request.messages:
        total += len(text_of(message.content))
        if isinstance(message, AssistantMessage) and message.tool_calls:
            total += sum(len(call.function.arguments) for call in message.tool_calls)
    return total


def enforce_chat_limits(request: ChatCompletionRequest, limits: LimitsSettings) -> None:
    """Raise a 400 with a specific code for the first limit the request breaks."""
    if len(request.messages) > limits.max_messages:
        raise TooManyMessagesError(
            f"The request has {len(request.messages)} messages; the limit is {limits.max_messages}."
        )

    chars = content_chars(request)
    if chars > limits.max_content_chars:
        raise ContentTooLongError(
            f"The messages contain {chars} characters of text; "
            f"the limit is {limits.max_content_chars}."
        )

    requested = request.token_limit()
    if requested is not None and requested > limits.max_output_tokens:
        raise MaxTokensTooLargeError(
            f"The request asks for up to {requested} output tokens; "
            f"the limit is {limits.max_output_tokens}."
        )


async def limited_chat_request(
    body: ChatCompletionRequest, settings: SettingsDep
) -> ChatCompletionRequest:
    # async def on purpose: a plain def dependency would run in a worker thread,
    # which costs more than this quick check.
    enforce_chat_limits(body, settings.limits)
    return body


# A route that declares ``body: LimitedChatRequest`` receives a request that has passed
# both schema validation and the limits above.
LimitedChatRequest = Annotated[ChatCompletionRequest, Depends(limited_chat_request)]
