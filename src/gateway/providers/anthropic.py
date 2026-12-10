"""Adapter for Anthropic's Messages API (``POST /v1/messages``).

Unlike OpenAI, this is a real translation layer, in both directions:

=====================  ============================  ===================================
Concept                OpenAI (our wire format)      Anthropic
=====================  ============================  ===================================
system prompt          ``system`` messages, anywhere  one top-level ``system`` field
tool results           ``tool`` role messages         ``tool_result`` blocks in a user turn
tool calls             ``tool_calls[].arguments``     ``tool_use`` blocks, ``input`` object
                       (JSON *text*)
turn order             any                            user/assistant alternate
``max_tokens``         optional                       required
input tokens           include cached tokens          exclude them (reported separately)
stop reason            ``finish_reason``              ``stop_reason``, other names
=====================  ============================  ===================================

Options with no Anthropic equivalent (``presence_penalty``, ``frequency_penalty``,
``seed``, message ``name``, image ``detail``) are best-effort hints and are dropped. One
that changes what the reply must *be* (``response_format``) can't be honoured, so the
request is refused rather than answered in the wrong shape.
"""

import json
import re
from collections.abc import AsyncIterator, Iterable
from typing import Any, assert_never

import httpx2
from pydantic import BaseModel, ValidationError

from gateway.domain import (
    ChatChunk,
    ChatRequest,
    ChatResult,
    ContentPart,
    ErrorCategory,
    FinishReason,
    ForcedTool,
    ImagePart,
    Message,
    ProviderError,
    Role,
    TextPart,
    ToolCall,
    ToolSpec,
    Usage,
)
from gateway.providers.base import MissingAPIKeyError
from gateway.providers.openai_compat import error_from_exception, error_from_response
from gateway.settings import AnthropicSettings


class UntranslatableRequestError(ValueError):
    """The request asks for something the Messages API can't do."""


# --- request body ---------------------------------------------------------------------------

_DATA_URL = re.compile(r"data:(?P<media_type>[\w.+-]+/[\w.+-]+);base64,(?P<data>.+)", re.DOTALL)

# Anthropic requires an input schema; OpenAI lets a function take no parameters.
_NO_PARAMETERS = {"type": "object", "properties": {}}


def _image(part: ImagePart) -> dict[str, Any]:
    if match := _DATA_URL.fullmatch(part.url):
        source = {"type": "base64", **match.groupdict()}
    elif part.url.startswith(("https://", "http://")):
        source = {"type": "url", "url": part.url}
    else:
        msg = "images must be an http(s) URL or a base64 data: URL"
        raise UntranslatableRequestError(msg)
    return {"type": "image", "source": source}


def _content_blocks(parts: Iterable[ContentPart]) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    for part in parts:
        match part:
            case TextPart(text=""):
                pass  # Anthropic rejects empty text blocks; an empty one says nothing.
            case TextPart(text=text):
                blocks.append({"type": "text", "text": text})
            case ImagePart():
                blocks.append(_image(part))
            case _:
                assert_never(part)
    return blocks


def _tool_input(call: ToolCall) -> dict[str, Any]:
    """OpenAI carries arguments as JSON *text*; Anthropic wants the parsed object."""
    try:
        arguments = json.loads(call.arguments) if call.arguments.strip() else {}
    except json.JSONDecodeError:
        arguments = None
    if not isinstance(arguments, dict):
        msg = f"tool call {call.id!r} has arguments that are not a JSON object"
        raise UntranslatableRequestError(msg)
    return arguments


def _turn(message: Message) -> tuple[str, list[dict[str, Any]]]:
    """One non-system message as (Anthropic role, content blocks)."""
    match message.role:
        case Role.USER:
            return "user", _content_blocks(message.content)
        case Role.ASSISTANT:
            uses = [
                {"type": "tool_use", "id": c.id, "name": c.name, "input": _tool_input(c)}
                for c in message.tool_calls
            ]
            return "assistant", _content_blocks(message.content) + uses
        case Role.TOOL:
            result: dict[str, Any] = {"type": "tool_result", "tool_use_id": message.tool_call_id}
            if message.text:
                result["content"] = message.text
            # Tool results are something the *user side* tells the model.
            return "user", [result]
        case Role.SYSTEM:  # pragma: no cover - split off by messages_body before this
            msg = "system messages go in the top-level system field"
            raise AssertionError(msg)
        case _:
            assert_never(message.role)


def _turns(messages: Iterable[Message]) -> list[dict[str, Any]]:
    """Messages as strictly alternating turns: consecutive turns with the same role are
    merged. That is also how parallel tool results (several ``tool`` messages in a row)
    become the single user turn of ``tool_result`` blocks that Anthropic requires."""
    turns: list[dict[str, Any]] = []
    for message in messages:
        role, blocks = _turn(message)
        if not blocks:
            continue
        if turns and turns[-1]["role"] == role:
            turns[-1]["content"].extend(blocks)
        else:
            turns.append({"role": role, "content": blocks})
    return turns


def _tool(tool: ToolSpec) -> dict[str, Any]:
    out: dict[str, Any] = {"name": tool.name, "input_schema": tool.parameters or _NO_PARAMETERS}
    if tool.description is not None:
        out["description"] = tool.description
    return out


def _tool_choice(request: ChatRequest) -> dict[str, Any] | None:
    choice: dict[str, Any] | None
    match request.tool_choice:
        case None:
            choice = {"type": "auto"} if request.parallel_tool_calls is False else None
        case "auto":
            choice = {"type": "auto"}
        case "required":
            choice = {"type": "any"}  # "call some tool": Anthropic's name for it
        case "none":
            return {"type": "none"}
        case ForcedTool(name=name):
            choice = {"type": "tool", "name": name}
        case _:
            assert_never(request.tool_choice)
    if choice is not None and request.parallel_tool_calls is False:
        choice["disable_parallel_tool_use"] = True
    return choice


def messages_body(request: ChatRequest, *, model: str, default_max_tokens: int) -> dict[str, Any]:
    """The JSON body for ``POST /v1/messages``. Raises ``UntranslatableRequestError``."""
    if request.response_format is not None:
        msg = "response_format (JSON mode, structured outputs) is not supported by Anthropic"
        raise UntranslatableRequestError(msg)
    system = [m.text for m in request.messages if m.role is Role.SYSTEM and m.text]
    body: dict[str, Any] = {
        "model": model,
        "max_tokens": request.max_tokens or default_max_tokens,
        "messages": _turns(m for m in request.messages if m.role is not Role.SYSTEM),
    }
    if system:
        # OpenAI allows system messages anywhere; Anthropic has one system prompt, so they
        # are joined in order. A mid-conversation instruction moves to the top.
        body["system"] = "\n\n".join(system)
    optional = {
        "temperature": request.temperature,  # Anthropic's range is 0-1; it rejects more
        "top_p": request.top_p,
    }
    body.update({key: value for key, value in optional.items() if value is not None})
    if request.stop:
        body["stop_sequences"] = list(request.stop)
    if request.user is not None:
        body["metadata"] = {"user_id": request.user}
    if request.tools:
        body["tools"] = [_tool(t) for t in request.tools]
    if (choice := _tool_choice(request)) is not None:
        body["tool_choice"] = choice
    return body


# --- 2xx response ----------------------------------------------------------------------------


class _Usage(BaseModel):
    input_tokens: int
    output_tokens: int
    cache_creation_input_tokens: int | None = None
    cache_read_input_tokens: int | None = None


class _Message(BaseModel):
    """The fields we read; anything else Anthropic adds is ignored."""

    id: str
    model: str
    content: list[dict[str, Any]]
    stop_reason: str | None
    usage: _Usage


def _finish_reason(stop_reason: str | None) -> FinishReason | None:
    match stop_reason:
        case "end_turn" | "stop_sequence":
            return FinishReason.STOP
        case "max_tokens" | "model_context_window_exceeded":
            return FinishReason.LENGTH
        case "tool_use":
            return FinishReason.TOOL_CALLS
        case "refusal":
            return FinishReason.CONTENT_FILTER  # stopped by the safety classifiers
        case _:
            return None  # unknown to us: the caller reports MALFORMED


def parse_message(content: bytes, *, provider: str) -> ChatResult:
    """A 2xx body as a ``ChatResult``; MALFORMED if it isn't a usable message."""

    def malformed(detail: str) -> ProviderError:
        return ProviderError(ErrorCategory.MALFORMED, detail, provider=provider, status=200)

    try:
        message = _Message.model_validate_json(content)
    except ValidationError as exc:
        detail = f"Unparseable message ({exc.error_count()} problems): {exc.errors()[0]['msg']}"
        raise malformed(detail) from None
    finish_reason = _finish_reason(message.stop_reason)
    if finish_reason is None:
        raise malformed(f"Unknown stop_reason {message.stop_reason!r}.")

    texts: list[str] = []
    tool_calls: list[ToolCall] = []
    for block in message.content:
        match block:
            case {"type": "text", "text": str(text)}:
                texts.append(text)
            case {"type": "tool_use", "id": str(id_), "name": str(name), "input": dict(args)}:
                tool_calls.append(ToolCall(id=id_, name=name, arguments=json.dumps(args)))
            case {"type": "text" | "tool_use"}:
                raise malformed(f"Malformed {block['type']} block.")
            case _:
                pass  # thinking, citations... blocks we don't relay

    usage = message.usage
    # Anthropic's input_tokens leaves out cached tokens; OpenAI's prompt_tokens includes
    # them. Normalise to "everything the model read", so cost accounting sees one meaning.
    input_tokens = (
        usage.input_tokens
        + (usage.cache_creation_input_tokens or 0)
        + (usage.cache_read_input_tokens or 0)
    )
    return ChatResult(
        model=message.model,
        content="".join(texts) if texts else None,
        finish_reason=finish_reason,
        usage=Usage(input_tokens, usage.output_tokens),
        tool_calls=tuple(tool_calls),
        provider_response_id=message.id,
    )


# --- the adapter ----------------------------------------------------------------------------


class AnthropicProvider:
    def __init__(
        self,
        client: httpx2.AsyncClient,
        settings: AnthropicSettings,
        *,
        name: str = "anthropic",
    ) -> None:
        if settings.api_key is None or not settings.api_key.get_secret_value():
            msg = "the Anthropic adapter needs an API key (GATEWAY_ANTHROPIC__API_KEY)"
            raise MissingAPIKeyError(msg)
        self._client = client
        self._name = name
        self._url = f"{str(settings.base_url).rstrip('/')}/messages"
        self._default_max_tokens = settings.default_max_tokens
        self._headers = {
            # The only place the key is unwrapped. Anthropic uses x-api-key, not Bearer.
            "x-api-key": settings.api_key.get_secret_value(),
            "anthropic-version": settings.version,
        }
        self._timeout = httpx2.Timeout(
            settings.timeout_s, connect=client.timeout.connect, pool=client.timeout.pool
        )

    @property
    def name(self) -> str:
        return self._name

    async def complete(self, request: ChatRequest, *, model: str) -> ChatResult:
        try:
            body = messages_body(request, model=model, default_max_tokens=self._default_max_tokens)
        except UntranslatableRequestError as exc:
            raise ProviderError(ErrorCategory.BAD_REQUEST, str(exc), provider=self._name) from None
        try:
            response = await self._client.post(
                self._url, json=body, headers=self._headers, timeout=self._timeout
            )
        except httpx2.RequestError as exc:
            raise error_from_exception(exc, provider=self._name) from exc
        if not response.is_success:
            # Anthropic's error body has error.message too; its request id header differs.
            raise error_from_response(response, provider=self._name, request_id_header="request-id")
        return parse_message(response.content, provider=self._name)

    def stream(self, request: ChatRequest, *, model: str) -> AsyncIterator[ChatChunk]:
        msg = f"{type(self).__name__}.stream() arrives in T32"
        raise NotImplementedError(msg)
