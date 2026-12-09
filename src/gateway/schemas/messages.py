"""Chat messages, one model per role, chosen by the ``role`` field."""

from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

# OpenAI's rule for function and participant names.
NAME_PATTERN = r"^[a-zA-Z0-9_-]{1,64}$"


class _Strict(BaseModel):
    """Unknown fields are an error: a typo like ``"contnet"`` must not be silently dropped."""

    model_config = ConfigDict(extra="forbid")


# --- content parts ----------------------------------------------------------------------


class TextPart(_Strict):
    type: Literal["text"]
    text: str


class ImageUrl(_Strict):
    url: str = Field(description="An https URL or a data: URL with base64 image data.")
    detail: Literal["auto", "low", "high"] = "auto"


class ImagePart(_Strict):
    type: Literal["image_url"]
    image_url: ImageUrl


UserContentPart = Annotated[TextPart | ImagePart, Field(discriminator="type")]


# --- tool calls inside messages ------------------------------------------------------------


class FunctionCall(_Strict):
    name: str = Field(pattern=NAME_PATTERN)
    arguments: str = Field(
        description="JSON-encoded arguments, exactly as the model produced them."
    )


class ToolCall(_Strict):
    id: str = Field(min_length=1)
    type: Literal["function"] = "function"
    function: FunctionCall


# --- one model per role -------------------------------------------------------------------


class SystemMessage(_Strict):
    role: Literal["system"]
    content: str | list[TextPart]
    name: str | None = Field(default=None, pattern=NAME_PATTERN)


class DeveloperMessage(_Strict):
    """OpenAI's newer name for system instructions on reasoning models."""

    role: Literal["developer"]
    content: str | list[TextPart]
    name: str | None = Field(default=None, pattern=NAME_PATTERN)


class UserMessage(_Strict):
    role: Literal["user"]
    content: str | list[UserContentPart]
    name: str | None = Field(default=None, pattern=NAME_PATTERN)


class AssistantMessage(_Strict):
    """A previous model turn, sent back as conversation history."""

    role: Literal["assistant"]
    content: str | list[TextPart] | None = None
    tool_calls: list[ToolCall] | None = None
    refusal: str | None = None
    name: str | None = Field(default=None, pattern=NAME_PATTERN)

    @model_validator(mode="after")
    def _says_something(self) -> Self:
        if self.content is None and not self.tool_calls and self.refusal is None:
            msg = "an assistant message needs content, tool_calls or refusal"
            raise ValueError(msg)
        return self


class ToolMessage(_Strict):
    """The result of a tool call, answering the assistant's ``tool_calls[].id``."""

    role: Literal["tool"]
    content: str | list[TextPart]
    tool_call_id: str = Field(min_length=1)


# Pydantic reads "role" first and validates against that one model only, so errors name
# the right fields ("tool_call_id missing") instead of listing failures for every role.
Message = Annotated[
    SystemMessage | DeveloperMessage | UserMessage | AssistantMessage | ToolMessage,
    Field(discriminator="role"),
]


def text_of(content: str | list[TextPart] | list[UserContentPart] | None) -> str:
    """The plain text of a message's content, ignoring non-text parts."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return "".join(part.text for part in content if isinstance(part, TextPart))


__all__ = [
    "AssistantMessage",
    "DeveloperMessage",
    "FunctionCall",
    "ImagePart",
    "ImageUrl",
    "Message",
    "SystemMessage",
    "TextPart",
    "ToolCall",
    "ToolMessage",
    "UserContentPart",
    "UserMessage",
    "text_of",
]
