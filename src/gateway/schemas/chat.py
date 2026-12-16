"""``POST /v1/chat/completions``: the request body, the response and the stream chunks.

Only parameters the gateway can honour (or safely pass through) are accepted. Any other
field is rejected with a 400 that names it, rather than silently ignored: a client that
sets ``logit_bias`` must not believe it took effect.
"""

from decimal import Decimal
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, PlainSerializer

from gateway.cost.calculate import format_usd
from gateway.schemas.base import StrictModel
from gateway.schemas.messages import NAME_PATTERN, Message

# --- tools ------------------------------------------------------------------------------


class FunctionDefinition(StrictModel):
    name: str = Field(pattern=NAME_PATTERN)
    description: str | None = None
    parameters: dict[str, Any] | None = Field(
        default=None, description="A JSON Schema object for the function's arguments."
    )
    strict: bool | None = None


class Tool(StrictModel):
    type: Literal["function"]
    function: FunctionDefinition


class NamedFunction(StrictModel):
    name: str = Field(pattern=NAME_PATTERN)


class NamedToolChoice(StrictModel):
    """Force the model to call this one function."""

    type: Literal["function"]
    function: NamedFunction


ToolChoice = Literal["none", "auto", "required"] | NamedToolChoice


# --- response_format ----------------------------------------------------------------------


class TextFormat(StrictModel):
    type: Literal["text"]


class JsonObjectFormat(StrictModel):
    """The reply must be valid JSON (any shape)."""

    type: Literal["json_object"]


class JsonSchemaSpec(StrictModel):
    name: str = Field(pattern=NAME_PATTERN)
    description: str | None = None
    # Named schema_ in Python because BaseModel already has a `schema` attribute.
    schema_: dict[str, Any] | None = Field(default=None, alias="schema")
    strict: bool | None = None

    model_config = ConfigDict(
        extra="forbid", strict=True, populate_by_name=True, serialize_by_alias=True
    )


class JsonSchemaFormat(StrictModel):
    """The reply must be JSON matching this schema (structured outputs)."""

    type: Literal["json_schema"]
    json_schema: JsonSchemaSpec


ResponseFormat = Annotated[
    TextFormat | JsonObjectFormat | JsonSchemaFormat, Field(discriminator="type")
]


# --- the request -------------------------------------------------------------------------


class StreamOptions(StrictModel):
    include_usage: bool = False


class ChatCompletionRequest(StrictModel):
    model: str = Field(min_length=1, description="A gateway model alias, such as `fast`.")
    messages: list[Message] = Field(min_length=1)

    stream: bool = False
    stream_options: StreamOptions | None = None

    max_tokens: int | None = Field(default=None, ge=1)
    max_completion_tokens: int | None = Field(default=None, ge=1)
    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, ge=0, le=1)
    presence_penalty: float | None = Field(default=None, ge=-2, le=2)
    frequency_penalty: float | None = Field(default=None, ge=-2, le=2)
    stop: str | Annotated[list[str], Field(min_length=1, max_length=4)] | None = None
    seed: int | None = None
    n: Literal[1] | None = Field(
        default=None, description="Only one choice per request is supported."
    )

    tools: list[Tool] | None = Field(default=None, min_length=1, max_length=128)
    tool_choice: ToolChoice | None = None
    parallel_tool_calls: bool | None = None
    response_format: ResponseFormat | None = None

    user: str | None = Field(default=None, max_length=256)
    metadata: dict[str, str] | None = None

    def token_limit(self) -> int | None:
        """The completion token cap the client asked for, under either parameter name."""
        return self.max_completion_tokens or self.max_tokens


# --- the response ------------------------------------------------------------------------

FinishReason = Literal["stop", "length", "tool_calls", "content_filter"]


def _absent(value: object) -> bool:
    return value is None


class PromptTokensDetails(BaseModel):
    cached_tokens: int = Field(default=0, ge=0)


# A cost as exact decimal text ("0.0000009"), never a float: JSON numbers are read as
# binary floats by most clients, and a float can't hold most decimal fractions exactly.
UsdText = Annotated[Decimal, PlainSerializer(format_usd, return_type=str, when_used="json")]


class Usage(BaseModel):
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)
    # Of prompt_tokens, those read from the provider's prompt cache. Left out when none.
    prompt_tokens_details: PromptTokensDetails | None = Field(default=None, exclude_if=_absent)
    # The gateway's own addition: what the request cost, in USD, at the price in force
    # when it was made. Left out when it can't be costed (a model with no price).
    cost_usd: UsdText | None = Field(default=None, exclude_if=_absent)


# Response-side tool calls are lenient (no name pattern, extra keys allowed): we must never
# reject a provider's answer by the rules we apply to client input.
class ResponseFunctionCall(BaseModel):
    name: str
    arguments: str


class ResponseToolCall(BaseModel):
    id: str
    type: Literal["function"] = "function"
    function: ResponseFunctionCall


class ResponseMessage(BaseModel):
    role: Literal["assistant"] = "assistant"
    content: str | None
    tool_calls: list[ResponseToolCall] | None = None
    refusal: str | None = None


class Choice(BaseModel):
    index: int = 0
    message: ResponseMessage
    finish_reason: FinishReason
    logprobs: None = None


class ChatCompletion(BaseModel):
    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str = Field(description="The provider model that actually answered.")
    choices: list[Choice]
    usage: Usage | None = None
    system_fingerprint: str | None = None


# --- stream chunks ---------------------------------------------------------------------


class FunctionCallDelta(BaseModel):
    name: str | None = None
    arguments: str | None = None


class ToolCallDelta(BaseModel):
    """A piece of a tool call: the id and name come first, the arguments in fragments."""

    index: int
    id: str | None = None
    type: Literal["function"] | None = None
    function: FunctionCallDelta | None = None


class Delta(BaseModel):
    role: Literal["assistant"] | None = None
    content: str | None = None
    tool_calls: list[ToolCallDelta] | None = None
    refusal: str | None = None


class ChunkChoice(BaseModel):
    index: int = 0
    delta: Delta
    finish_reason: FinishReason | None = None
    logprobs: None = None


class ChatCompletionChunk(BaseModel):
    id: str
    object: Literal["chat.completion.chunk"] = "chat.completion.chunk"
    created: int
    model: str
    choices: list[ChunkChoice]
    usage: Usage | None = None
    system_fingerprint: str | None = None
