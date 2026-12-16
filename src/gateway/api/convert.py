"""Translate between the OpenAI wire models (``schemas``) and the domain types (``domain``).

This is the only module that knows both. Inbound: a validated ``ChatCompletionRequest``
becomes a ``ChatRequest``. Outbound: a ``ChatResult`` or ``ChatChunk`` becomes what the
OpenAI API would have sent.
"""

from decimal import Decimal
from typing import assert_never

from gateway.domain import (
    ChatChunk,
    ChatRequest,
    ChatResult,
    ContentPart,
    FinishReason,
    ForcedTool,
    ImagePart,
    JsonObjectFormat,
    JsonSchemaFormat,
    Message,
    ResponseFormat,
    Role,
    TextPart,
    ToolCall,
    ToolChoice,
    ToolSpec,
    Usage,
)
from gateway.schemas import chat as wire
from gateway.schemas import messages as wire_msg

# --- inbound: wire → domain -----------------------------------------------------------------


def _parts(
    content: str | list[wire_msg.TextPart] | list[wire_msg.UserContentPart] | None,
) -> tuple[ContentPart, ...]:
    if content is None:
        return ()
    if isinstance(content, str):
        return (TextPart(content),)
    parts: list[ContentPart] = []
    for part in content:
        if isinstance(part, wire_msg.TextPart):
            parts.append(TextPart(part.text))
        else:
            parts.append(ImagePart(part.image_url.url, part.image_url.detail))
    return tuple(parts)


def _message(message: wire_msg.Message) -> Message:
    match message:
        case wire_msg.SystemMessage() | wire_msg.DeveloperMessage():
            # "developer" is OpenAI's newer name for the same thing; providers know "system".
            return Message(role=Role.SYSTEM, content=_parts(message.content), name=message.name)
        case wire_msg.UserMessage():
            return Message(role=Role.USER, content=_parts(message.content), name=message.name)
        case wire_msg.AssistantMessage():
            content = _parts(message.content)
            if not content and message.refusal is not None:
                # No provider takes a refusal back as input; keep what was said as text.
                content = (TextPart(message.refusal),)
            calls = tuple(
                ToolCall(id=c.id, name=c.function.name, arguments=c.function.arguments)
                for c in message.tool_calls or ()
            )
            return Message(
                role=Role.ASSISTANT, content=content, tool_calls=calls, name=message.name
            )
        case wire_msg.ToolMessage():
            return Message(
                role=Role.TOOL,
                content=_parts(message.content),
                tool_call_id=message.tool_call_id,
            )
        case _:
            assert_never(message)


def _tool_choice(choice: wire.ToolChoice | None) -> ToolChoice | None:
    if isinstance(choice, wire.NamedToolChoice):
        return ForcedTool(choice.function.name)
    return choice


def _response_format(
    fmt: wire.TextFormat | wire.JsonObjectFormat | wire.JsonSchemaFormat | None,
) -> ResponseFormat | None:
    match fmt:
        case None | wire.TextFormat():
            return None  # plain text is the default
        case wire.JsonObjectFormat():
            return JsonObjectFormat()
        case wire.JsonSchemaFormat(json_schema=spec):
            return JsonSchemaFormat(
                name=spec.name,
                schema=spec.schema_,
                description=spec.description,
                strict=spec.strict,
            )
        case _:
            assert_never(fmt)


def to_domain(request: wire.ChatCompletionRequest) -> ChatRequest:
    """The validated wire request as a ``ChatRequest``.

    Streaming options are not carried over: whether to stream is decided by which
    provider method is called, and usage is always requested from providers.
    """
    stop = request.stop
    return ChatRequest(
        model=request.model,
        messages=tuple(_message(m) for m in request.messages),
        max_tokens=request.token_limit(),
        temperature=request.temperature,
        top_p=request.top_p,
        presence_penalty=request.presence_penalty,
        frequency_penalty=request.frequency_penalty,
        stop=(stop,) if isinstance(stop, str) else tuple(stop or ()),
        seed=request.seed,
        tools=tuple(
            ToolSpec(
                name=t.function.name,
                description=t.function.description,
                parameters=t.function.parameters,
                strict=t.function.strict,
            )
            for t in request.tools or ()
        ),
        tool_choice=_tool_choice(request.tool_choice),
        parallel_tool_calls=request.parallel_tool_calls,
        response_format=_response_format(request.response_format),
        user=request.user,
        metadata=dict(request.metadata or {}),
    )


# --- outbound: domain → wire ----------------------------------------------------------------

# A table rather than `.value`: mypy then checks every value is a valid wire literal, and a
# test checks every FinishReason has a row.
FINISH_REASONS: dict[FinishReason, wire.FinishReason] = {
    FinishReason.STOP: "stop",
    FinishReason.LENGTH: "length",
    FinishReason.TOOL_CALLS: "tool_calls",
    FinishReason.CONTENT_FILTER: "content_filter",
}


def _usage(usage: Usage, cost: Decimal | None) -> wire.Usage:
    cached = usage.cached_input_tokens
    return wire.Usage(
        prompt_tokens=usage.input_tokens,
        completion_tokens=usage.output_tokens,
        total_tokens=usage.total_tokens,
        prompt_tokens_details=wire.PromptTokensDetails(cached_tokens=cached) if cached else None,
        cost_usd=cost,
    )


def to_chat_completion(
    result: ChatResult, *, id: str, created: int, cost: Decimal | None = None
) -> wire.ChatCompletion:
    """``id`` and ``created`` are the gateway's, not the provider's. ``cost`` goes in
    ``usage.cost_usd``, when known."""
    tool_calls = [
        wire.ResponseToolCall(
            id=call.id,
            function=wire.ResponseFunctionCall(name=call.name, arguments=call.arguments),
        )
        for call in result.tool_calls
    ]
    message = wire.ResponseMessage(
        content=result.content, tool_calls=tool_calls or None, refusal=result.refusal
    )
    return wire.ChatCompletion(
        id=id,
        created=created,
        model=result.model,
        choices=[wire.Choice(message=message, finish_reason=FINISH_REASONS[result.finish_reason])],
        usage=_usage(result.usage, cost),
    )


def to_chat_completion_chunks(
    chunk: ChatChunk,
    *,
    id: str,
    created: int,
    model: str,
    first: bool = False,
    cost: Decimal | None = None,
) -> list[wire.ChatCompletionChunk]:
    """Zero, one or two wire chunks for one domain chunk.

    OpenAI sends usage in a chunk of its own, with no choices, after the finish reason.
    Some providers report both together, so a chunk carrying both becomes two.
    ``first`` adds ``role: "assistant"`` to the delta, as OpenAI's first chunk has it.
    ``cost`` (the cost of the chunk's usage) goes in the usage chunk's ``cost_usd``.
    """
    out: list[wire.ChatCompletionChunk] = []
    has_delta = (
        first
        or chunk.content is not None
        or bool(chunk.tool_calls)
        or chunk.refusal is not None
        or chunk.finish_reason is not None
    )
    if has_delta:
        delta = wire.Delta(
            role="assistant" if first else None,
            content=chunk.content,
            refusal=chunk.refusal,
            tool_calls=[
                wire.ToolCallDelta(
                    index=d.index,
                    id=d.id,
                    type="function" if d.id is not None else None,
                    function=wire.FunctionCallDelta(name=d.name, arguments=d.arguments),
                )
                for d in chunk.tool_calls
            ]
            or None,
        )
        finish = None if chunk.finish_reason is None else FINISH_REASONS[chunk.finish_reason]
        out.append(
            wire.ChatCompletionChunk(
                id=id,
                created=created,
                model=model,
                choices=[wire.ChunkChoice(delta=delta, finish_reason=finish)],
            )
        )
    if chunk.usage is not None:
        out.append(
            wire.ChatCompletionChunk(
                id=id, created=created, model=model, choices=[], usage=_usage(chunk.usage, cost)
            )
        )
    return out
