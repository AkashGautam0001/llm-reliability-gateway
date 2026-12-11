"""Capabilities: the flag set, what a request requires, and its size estimate."""

from typing import Any

import pytest

from gateway.domain import (
    ChatRequest,
    ImagePart,
    JsonObjectFormat,
    JsonSchemaFormat,
    Message,
    Role,
    TextPart,
    ToolCall,
    ToolSpec,
)
from gateway.routing import Capability, estimate_tokens, required_capabilities

C = Capability


def user(*parts: TextPart | ImagePart) -> Message:
    return Message(role=Role.USER, content=parts or (TextPart("hi"),))


def request(*messages: Message, **options: Any) -> ChatRequest:
    return ChatRequest(model="fast", messages=messages or (user(),), **options)


# --- the flag set ----------------------------------------------------------------------------


def test_parse_and_names() -> None:
    parsed = Capability.parse(["tools", "VISION", "tools"])

    assert parsed == C.TOOLS | C.VISION
    assert parsed.names() == ["tools", "vision"]
    assert Capability.parse([]) == C(0)
    assert C(0).names() == []


def test_parse_rejects_unknown_names() -> None:
    with pytest.raises(ValueError, match=r"unknown capabilities \['telepathy'\]"):
        Capability.parse(["tools", "telepathy"])


def test_subset_test_is_one_bit_operation() -> None:
    available = C.STREAMING | C.TOOLS

    assert C.TOOLS in available
    assert (C.TOOLS | C.VISION) not in available
    assert (C.TOOLS | C.VISION) & ~available == C.VISION  # exactly what's missing
    assert C(0) in available  # a plain request fits every model


# --- what a request requires -----------------------------------------------------------------

WEATHER = ToolSpec(name="weather")
CALL = ToolCall("call_1", "weather", "{}")

REQUIREMENTS = {
    "plain-text": (request(), False, C(0)),
    "streaming": (request(), True, C.STREAMING),
    "tool-definitions": (request(tools=(WEATHER,)), False, C.TOOLS),
    "tool-call-history": (
        request(user(), Message(role=Role.ASSISTANT, tool_calls=(CALL,))),
        False,
        C.TOOLS,
    ),
    "tool-result-history": (
        request(user(), Message(role=Role.TOOL, content=(TextPart("18C"),), tool_call_id="call_1")),
        False,
        C.TOOLS,
    ),
    "json-object": (request(response_format=JsonObjectFormat()), False, C.JSON_MODE),
    "json-schema": (request(response_format=JsonSchemaFormat(name="s")), False, C.JSON_MODE),
    "image": (request(user(TextPart("what?"), ImagePart("https://x/y.png"))), False, C.VISION),
    "everything": (
        request(
            user(ImagePart("https://x/y.png")),
            tools=(WEATHER,),
            response_format=JsonObjectFormat(),
        ),
        True,
        C.STREAMING | C.TOOLS | C.JSON_MODE | C.VISION,
    ),
}


@pytest.mark.parametrize(
    ("req", "streaming", "expected"), REQUIREMENTS.values(), ids=REQUIREMENTS.keys()
)
def test_required_capabilities(req: ChatRequest, streaming: bool, expected: Capability) -> None:
    assert required_capabilities(req, streaming=streaming) == expected


# --- size estimate ---------------------------------------------------------------------------


def test_text_is_about_four_characters_per_token() -> None:
    assert estimate_tokens(request(user(TextPart("x" * 400)))) == 100
    assert estimate_tokens(request(user(TextPart("x" * 401)))) == 101  # rounded up


def test_everything_the_model_reads_counts() -> None:
    req = request(
        user(TextPart("a" * 40), ImagePart("https://x/y.png"), ImagePart("https://x/z.png")),
        Message(role=Role.ASSISTANT, tool_calls=(ToolCall("c", "w" * 4, "{" + "a" * 34 + "}"),)),
        tools=(ToolSpec(name="n" * 4, description="d" * 16, parameters={"type": "object"}),),
    )

    # text 40 + tool call 4 + 36 + tool spec 4 + 16 + len("{'type': 'object'}")=18 -> 118 chars
    assert estimate_tokens(req) == 30 + 2 * 85


def test_max_tokens_reserves_output_space() -> None:
    assert estimate_tokens(request(max_tokens=1000)) == 1 + 1000
