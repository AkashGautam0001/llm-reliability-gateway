"""The gateway's own, provider-neutral shapes for a chat call.

The OpenAI wire models (``gateway.schemas``) exist to validate untrusted JSON at the edge.
Past the edge, everything (router, executor, cache, adapters) speaks these types instead,
so a second wire format, such as Anthropic's, is just another adapter, not a rewrite.

Plain frozen dataclasses, not Pydantic: the data is already validated, so we want cheap
construction, immutability, and no validation on every copy. Collections are tuples so
the objects stay immutable (``frozen`` alone is shallow). The two JSON-schema dicts
(tool parameters and the response schema) stay dicts: we pass them through, unread.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Literal


class Role(StrEnum):
    SYSTEM = "system"  # OpenAI's "developer" role arrives here as SYSTEM
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class FinishReason(StrEnum):
    STOP = "stop"
    LENGTH = "length"
    TOOL_CALLS = "tool_calls"
    CONTENT_FILTER = "content_filter"


# --- messages -------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TextPart:
    text: str


@dataclass(frozen=True, slots=True)
class ImagePart:
    url: str  # https or data: URL
    detail: Literal["auto", "low", "high"] = "auto"


ContentPart = TextPart | ImagePart


@dataclass(frozen=True, slots=True)
class ToolCall:
    id: str
    name: str
    arguments: str  # JSON text, exactly as the model produced it; may be invalid JSON


@dataclass(frozen=True, slots=True, kw_only=True)
class Message:
    role: Role
    content: tuple[ContentPart, ...] = ()
    tool_calls: tuple[ToolCall, ...] = ()  # assistant only
    tool_call_id: str | None = None  # tool only: which call this answers
    name: str | None = None

    @property
    def text(self) -> str:
        """The message's text, with images left out."""
        return "".join(part.text for part in self.content if isinstance(part, TextPart))


# --- request options ------------------------------------------------------------------------


@dataclass(frozen=True, slots=True, kw_only=True)
class ToolSpec:
    name: str
    description: str | None = None
    parameters: Mapping[str, Any] | None = None  # JSON Schema
    strict: bool | None = None


@dataclass(frozen=True, slots=True)
class ForcedTool:
    """``tool_choice`` naming one function the model must call."""

    name: str


ToolChoice = Literal["none", "auto", "required"] | ForcedTool


@dataclass(frozen=True, slots=True)
class JsonObjectFormat:
    """The reply must be a JSON object, of any shape."""


@dataclass(frozen=True, slots=True, kw_only=True)
class JsonSchemaFormat:
    """The reply must be JSON matching ``schema`` (structured outputs)."""

    name: str
    schema: Mapping[str, Any] | None = None
    description: str | None = None
    strict: bool | None = None


# None means plain text, the default.
ResponseFormat = JsonObjectFormat | JsonSchemaFormat


@dataclass(frozen=True, slots=True, kw_only=True)
class ChatRequest:
    """One chat call, as the client asked for it. ``model`` is the client's alias, not a
    provider model: the router picks those, and passes each adapter its own model name."""

    model: str
    messages: tuple[Message, ...]
    max_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    presence_penalty: float | None = None
    frequency_penalty: float | None = None
    stop: tuple[str, ...] = ()
    seed: int | None = None
    tools: tuple[ToolSpec, ...] = ()
    tool_choice: ToolChoice | None = None
    parallel_tool_calls: bool | None = None
    response_format: ResponseFormat | None = None
    user: str | None = None
    metadata: Mapping[str, str] = field(default_factory=dict)


# --- results --------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Usage:
    """Tokens one call used. ``input_tokens`` is everything the model read, cached or
    not; ``cached_input_tokens`` is the part of it read from the provider's prompt cache
    (billed at a discount)."""

    input_tokens: int
    output_tokens: int
    cached_input_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass(frozen=True, slots=True, kw_only=True)
class ChatResult:
    """A finished, non-streamed completion."""

    model: str  # the provider model that actually answered
    content: str | None
    finish_reason: FinishReason
    usage: Usage
    tool_calls: tuple[ToolCall, ...] = ()
    refusal: str | None = None
    provider_response_id: str | None = None  # for support tickets with the provider


@dataclass(frozen=True, slots=True, kw_only=True)
class ToolCallDelta:
    """A fragment of a streamed tool call: id and name come first, arguments in pieces."""

    index: int
    id: str | None = None
    name: str | None = None
    arguments: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class ChatChunk:
    """One streamed event. Usually only one field is set; the last chunks carry the
    finish reason and then the usage."""

    content: str | None = None
    tool_calls: tuple[ToolCallDelta, ...] = ()
    refusal: str | None = None
    finish_reason: FinishReason | None = None
    usage: Usage | None = None
