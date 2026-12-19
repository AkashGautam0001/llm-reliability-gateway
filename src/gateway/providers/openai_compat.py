"""The OpenAI chat-completions wire format, from the adapter's side.

Shared by every adapter whose upstream speaks this format: the mock, OpenAI itself,
and any other OpenAI-compatible server. Three jobs:

* build the upstream request body from a ``ChatRequest``;
* parse a 2xx body into a ``ChatResult`` (or fail with MALFORMED);
* turn a non-2xx response or a transport exception into a categorised ``ProviderError``.
"""

import json
import math
from collections.abc import AsyncIterator, Mapping
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any, assert_never

import httpx2
from pydantic import SecretStr, ValidationError

from gateway.domain import (
    ChatChunk,
    ChatRequest,
    ChatResult,
    ContentPart,
    ErrorCategory,
    FinishReason,
    ForcedTool,
    ImagePart,
    JsonObjectFormat,
    JsonSchemaFormat,
    Message,
    ProviderError,
    Role,
    TextPart,
    ToolCall,
    ToolCallDelta,
    Usage,
)
from gateway.providers.base import CallTimeouts
from gateway.providers.http import call_timeout
from gateway.providers.sse import iter_sse_events
from gateway.schemas.chat import ChatCompletion, ChatCompletionChunk
from gateway.schemas.chat import Usage as WireUsage

# Provider error messages go to logs, never to clients; still, keep a log line bounded.
MAX_ERROR_MESSAGE_CHARS = 500

# --- request body -------------------------------------------------------------------------


def _part(part: ContentPart) -> dict[str, Any]:
    match part:
        case TextPart(text=text):
            return {"type": "text", "text": text}
        case ImagePart(url=url, detail=detail):
            return {"type": "image_url", "image_url": {"url": url, "detail": detail}}
        case _:
            assert_never(part)


def _content(message: Message) -> str | list[dict[str, Any]] | None:
    parts = message.content
    if not parts:
        # Only an assistant turn that just calls tools may have no content at all.
        return None if message.role is Role.ASSISTANT and message.tool_calls else ""
    if len(parts) == 1 and isinstance(parts[0], TextPart):
        return parts[0].text  # the plain-string form every compatible server accepts
    return [_part(p) for p in parts]


def _message(message: Message) -> dict[str, Any]:
    out: dict[str, Any] = {"role": message.role.value, "content": _content(message)}
    if message.name is not None:
        out["name"] = message.name
    if message.tool_calls:
        out["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {"name": call.name, "arguments": call.arguments},
            }
            for call in message.tool_calls
        ]
    if message.tool_call_id is not None:
        out["tool_call_id"] = message.tool_call_id
    return out


def chat_body(request: ChatRequest, *, model: str, stream: bool = False) -> dict[str, Any]:
    """The JSON body for ``POST /chat/completions``. Unset options are left out, so the
    upstream applies its own defaults."""
    body: dict[str, Any] = {
        "model": model,
        "messages": [_message(m) for m in request.messages],
    }
    optional: dict[str, Any] = {
        "max_completion_tokens": request.max_tokens,
        "temperature": request.temperature,
        "top_p": request.top_p,
        "presence_penalty": request.presence_penalty,
        "frequency_penalty": request.frequency_penalty,
        "seed": request.seed,
        "parallel_tool_calls": request.parallel_tool_calls,
        "user": request.user,
    }
    body.update({key: value for key, value in optional.items() if value is not None})
    if request.stop:
        body["stop"] = list(request.stop)
    if request.tools:
        body["tools"] = [
            {
                "type": "function",
                "function": {
                    key: value
                    for key, value in {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.parameters,
                        "strict": tool.strict,
                    }.items()
                    if value is not None
                },
            }
            for tool in request.tools
        ]
    match request.tool_choice:
        case None:
            pass
        case ForcedTool(name=name):
            body["tool_choice"] = {"type": "function", "function": {"name": name}}
        case str() as choice:
            body["tool_choice"] = choice
        case _:
            assert_never(request.tool_choice)
    match request.response_format:
        case None:
            pass
        case JsonObjectFormat():
            body["response_format"] = {"type": "json_object"}
        case JsonSchemaFormat() as fmt:
            spec = {
                "name": fmt.name,
                "schema": fmt.schema,
                "description": fmt.description,
                "strict": fmt.strict,
            }
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {k: v for k, v in spec.items() if v is not None},
            }
        case _:
            assert_never(request.response_format)
    if stream:
        body["stream"] = True
        # Always ask for usage: cost accounting needs it, whatever the client asked for.
        body["stream_options"] = {"include_usage": True}
    return body


# --- 2xx response ----------------------------------------------------------------------------


def parse_completion(content: bytes, *, provider: str) -> ChatResult:
    """A 2xx body as a ``ChatResult``; MALFORMED if it isn't a usable completion."""
    try:
        completion = ChatCompletion.model_validate_json(content)
    except ValidationError as exc:
        raise ProviderError(
            ErrorCategory.MALFORMED,
            f"Unparseable completion ({exc.error_count()} problems): {exc.errors()[0]['msg']}",
            provider=provider,
            status=200,
        ) from None
    if not completion.choices:
        raise ProviderError(
            ErrorCategory.MALFORMED, "Completion has no choices.", provider=provider, status=200
        )
    if completion.usage is None:
        # Without usage we can't account for cost; treat it as a broken response.
        raise ProviderError(
            ErrorCategory.MALFORMED, "Completion has no usage.", provider=provider, status=200
        )
    choice = completion.choices[0]
    message = choice.message
    return ChatResult(
        model=completion.model,
        content=message.content,
        finish_reason=FinishReason(choice.finish_reason),
        usage=_usage(completion.usage),
        tool_calls=tuple(
            ToolCall(id=c.id, name=c.function.name, arguments=c.function.arguments)
            for c in message.tool_calls or ()
        ),
        refusal=message.refusal,
        provider_response_id=completion.id,
    )


def _usage(usage: WireUsage) -> Usage:
    details = usage.prompt_tokens_details
    cached = details.cached_tokens if details is not None else 0
    return Usage(usage.prompt_tokens, usage.completion_tokens, cached)


# --- stream chunks ---------------------------------------------------------------------------

DONE = "[DONE]"


def parse_chunk(data: str, *, provider: str) -> ChatChunk | None:
    """One SSE ``data`` payload as a ``ChatChunk``; ``None`` if it carries nothing (like
    OpenAI's first chunk, which only says ``role: assistant``).

    A payload of ``{"error": ...}`` is the upstream failing mid-stream: SERVER. Anything
    else that isn't a valid chunk is MALFORMED.
    """
    try:
        payload = json.loads(data)
    except ValueError:
        payload = None
    if isinstance(payload, dict) and isinstance(payload.get("error"), dict):
        message = str(payload["error"].get("message") or "error event in stream")
        raise ProviderError(
            ErrorCategory.SERVER, message[:MAX_ERROR_MESSAGE_CHARS], provider=provider, status=200
        )
    try:
        chunk = ChatCompletionChunk.model_validate(payload)
    except ValidationError as exc:
        raise ProviderError(
            ErrorCategory.MALFORMED,
            f"Unparseable stream chunk ({exc.error_count()} problems): {exc.errors()[0]['msg']}",
            provider=provider,
            status=200,
        ) from None
    usage = _usage(chunk.usage) if chunk.usage else None
    if not chunk.choices:
        return ChatChunk(usage=usage) if usage is not None else None
    choice = chunk.choices[0]
    delta = choice.delta
    out = ChatChunk(
        content=delta.content or None,
        tool_calls=tuple(
            ToolCallDelta(
                index=call.index,
                id=call.id,
                name=call.function.name if call.function else None,
                arguments=call.function.arguments if call.function else None,
            )
            for call in delta.tool_calls or ()
        ),
        # OpenAI opens with empty strings ("content": "" or "refusal": ""): no news.
        refusal=delta.refusal or None,
        finish_reason=FinishReason(choice.finish_reason) if choice.finish_reason else None,
        usage=usage,
    )
    return None if out == ChatChunk() else out


# --- errors ---------------------------------------------------------------------------------


def retry_after_from(headers: httpx2.Headers) -> float | None:
    """How long the upstream asks us to wait. ``retry-after-ms`` (OpenAI's, more precise)
    wins over the standard ``Retry-After``, as in the OpenAI SDK."""
    milliseconds = headers.get("retry-after-ms")
    if milliseconds is not None:
        seconds = parse_retry_after(milliseconds)
        if seconds is not None:
            return seconds / 1000
    return parse_retry_after(headers.get("retry-after"))


def parse_retry_after(value: str | None, *, now: datetime | None = None) -> float | None:
    """``Retry-After`` in seconds. It may be a number of seconds or an HTTP date."""
    if value is None:
        return None
    try:
        seconds = float(value)
    except ValueError:
        try:
            when = parsedate_to_datetime(value)
        except (TypeError, ValueError):
            return None
        seconds = (when - (now or datetime.now(UTC))).total_seconds()
    if not math.isfinite(seconds):
        return None
    return max(0.0, seconds)


def _error_details(response: httpx2.Response) -> tuple[str, str | None]:
    """The upstream's error message and code, from an OpenAI-style error body if any."""
    message = response.reason_phrase or f"HTTP {response.status_code}"
    code: str | None = None
    try:
        error = response.json().get("error")
    except (ValueError, AttributeError):
        error = None
    if isinstance(error, dict):
        if isinstance(error.get("message"), str):
            message = error["message"]
        if isinstance(error.get("code"), str):
            code = error["code"]
    return message[:MAX_ERROR_MESSAGE_CHARS], code


# Error codes that mean "refused by the safety system", whatever the status.
CONTENT_POLICY_CODES = frozenset({"content_policy_violation", "content_filter"})


def _category_for_status(status: int, code: str | None) -> ErrorCategory:
    if status == 429:
        if code == "insufficient_quota":
            # Our account is out of credit: a billing problem, not load. Waiting won't
            # fix it, so it is not RATE_LIMITED; like a bad key, it is ours to fix.
            return ErrorCategory.AUTH
        return ErrorCategory.RATE_LIMITED
    if status in (401, 402, 403):
        # Our key or our billing (402): the client can't fix it, and waiting won't.
        return ErrorCategory.AUTH
    if status == 408:
        return ErrorCategory.TIMEOUT
    if status >= 500:
        return ErrorCategory.SERVER
    if status >= 400:
        if code in CONTENT_POLICY_CODES:
            return ErrorCategory.CONTENT_POLICY
        return ErrorCategory.BAD_REQUEST
    # 1xx/3xx where a final 2xx belongs: we don't follow redirects, so this is broken.
    return ErrorCategory.MALFORMED


def error_from_response(
    response: httpx2.Response, *, provider: str, request_id_header: str = "x-request-id"
) -> ProviderError:
    """A ``ProviderError`` for a non-2xx response.

    Also used for upstreams with OpenAI-*like* errors: any body with ``error.message``
    (Anthropic's has one), and the request id under whichever header they use."""
    message, code = _error_details(response)
    return ProviderError(
        _category_for_status(response.status_code, code),
        message,
        provider=provider,
        status=response.status_code,
        retry_after_s=retry_after_from(response.headers),
        upstream_request_id=response.headers.get(request_id_header),
    )


def error_from_exception(exc: httpx2.RequestError, *, provider: str) -> ProviderError:
    """A ``ProviderError`` for a request that got no complete response."""
    timeout: str | None = None
    if isinstance(exc, httpx2.TimeoutException):
        category = ErrorCategory.TIMEOUT
        # Waiting for a pooled connection counts as connecting (see ``call_timeout``).
        connecting = isinstance(exc, httpx2.ConnectTimeout | httpx2.PoolTimeout)
        timeout = "connect" if connecting else "read"
    elif isinstance(exc, httpx2.TransportError):
        category = ErrorCategory.CONNECTION  # refused, reset, closed mid-body...
    else:
        category = ErrorCategory.MALFORMED  # e.g. a body we couldn't decode
    return ProviderError(
        category, f"{type(exc).__name__}: {exc}", provider=provider, timeout=timeout
    )


# --- the adapter ----------------------------------------------------------------------------


class OpenAICompatibleProvider:
    """An adapter for any upstream that speaks OpenAI's chat-completions API.

    Subclasses only say *where* and *who* (URL, credentials, extra headers): the mock and
    OpenAI itself differ in nothing else. It takes the app's shared client rather than
    making one: the client and its connection pool belong to the app's lifespan.
    """

    def __init__(
        self,
        client: httpx2.AsyncClient,
        *,
        name: str,
        base_url: str,
        timeout_s: float,
        api_key: SecretStr | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        self._client = client
        self._name = name
        self._url = f"{base_url.rstrip('/')}/chat/completions"
        self._headers = dict(headers or {})
        if api_key is not None:
            # The only place the key is unwrapped: it goes into a header and nowhere else.
            self._headers["authorization"] = f"Bearer {api_key.get_secret_value()}"
        # This provider's read timeout; connect and pool timeouts stay the client's.
        self._timeout = httpx2.Timeout(
            timeout_s, connect=client.timeout.connect, pool=client.timeout.pool
        )

    @property
    def name(self) -> str:
        return self._name

    async def complete(
        self, request: ChatRequest, *, model: str, timeouts: CallTimeouts | None = None
    ) -> ChatResult:
        try:
            response = await self._client.post(
                self._url,
                json=chat_body(request, model=model),
                headers=self._headers,
                timeout=call_timeout(self._timeout, timeouts),
            )
        except httpx2.RequestError as exc:
            raise error_from_exception(exc, provider=self._name) from exc
        if not response.is_success:
            raise error_from_response(response, provider=self._name)
        return parse_completion(response.content, provider=self._name)

    async def stream(
        self, request: ChatRequest, *, model: str, timeouts: CallTimeouts | None = None
    ) -> AsyncIterator[ChatChunk]:
        """Stream the completion, one ``ChatChunk`` at a time, as the upstream sends them.

        ``client.stream()`` returns as soon as the headers arrive and reads the body only
        as we ask for lines, so each chunk is passed on as soon as it is read, and the
        upstream is never read faster than our client takes chunks (backpressure).
        Leaving the ``async with`` (at the end, on an error, or when the caller closes
        this generator because its own client went away) closes the upstream connection.

        The provider's read timeout applies to *each* read: it is the longest silence
        allowed between chunks, not a limit on the whole stream.
        """
        try:
            async with self._client.stream(
                "POST",
                self._url,
                json=chat_body(request, model=model, stream=True),
                headers=self._headers,
                timeout=call_timeout(self._timeout, timeouts),
            ) as response:
                if not response.is_success:
                    await response.aread()  # the error body, for the message
                    raise error_from_response(response, provider=self._name)
                finished = False
                async for event in iter_sse_events(response.aiter_lines()):
                    if event.data == DONE:
                        if not finished:
                            # [DONE] with no finish reason: complete or cut short? Unknown.
                            raise ProviderError(
                                ErrorCategory.MALFORMED,
                                "The stream ended without a finish reason.",
                                provider=self._name,
                                status=response.status_code,
                            )
                        return
                    chunk = parse_chunk(event.data, provider=self._name)
                    if chunk is not None:
                        finished = finished or chunk.finish_reason is not None
                        yield chunk
        except httpx2.RequestError as exc:
            raise error_from_exception(exc, provider=self._name) from exc
        # The body ended cleanly but without [DONE]: we can't tell a complete answer
        # from one cut short, so it isn't trusted.
        raise ProviderError(
            ErrorCategory.MALFORMED,
            "The stream ended without [DONE].",
            provider=self._name,
            status=response.status_code,
        )
