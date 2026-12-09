"""Wire ↔ domain conversions."""

import json
from pathlib import Path
from typing import Any

import openai.types.chat as sdk
import pytest

from gateway.api.convert import (
    FINISH_REASONS,
    to_chat_completion,
    to_chat_completion_chunks,
    to_domain,
)
from gateway.domain import (
    ChatChunk,
    ChatResult,
    FinishReason,
    ForcedTool,
    ImagePart,
    JsonObjectFormat,
    JsonSchemaFormat,
    Role,
    TextPart,
    ToolCall,
    ToolCallDelta,
    Usage,
)
from gateway.schemas.chat import ChatCompletionRequest

REQUESTS = Path(__file__).parents[1] / "fixtures" / "openai" / "requests"


def parse(name: str) -> ChatCompletionRequest:
    return ChatCompletionRequest.model_validate_json((REQUESTS / name).read_text("utf-8"))


def minimal(**extra: Any) -> ChatCompletionRequest:
    return ChatCompletionRequest.model_validate(
        {"model": "fast", "messages": [{"role": "user", "content": "hi"}], **extra}
    )


# --- inbound --------------------------------------------------------------------------------


@pytest.mark.parametrize("path", sorted(REQUESTS.glob("*.json")), ids=lambda p: p.stem)
def test_every_fixture_converts(path: Path) -> None:
    request = to_domain(parse(path.name))

    assert request.messages


def test_developer_becomes_system() -> None:
    request = to_domain(parse("basic.json"))

    assert [m.role for m in request.messages] == [Role.SYSTEM, Role.USER]
    assert request.messages[0].text == "You are a helpful assistant."


def test_parameters_carry_over() -> None:
    request = to_domain(parse("system_and_params.json"))

    assert request.model == "gpt-4o-mini"
    assert request.messages[1].name == "ada"
    assert request.temperature == 0.7
    assert request.max_tokens == 300  # from max_completion_tokens
    assert request.stop == ("\n\n\n",)
    assert request.seed == 42
    assert request.user == "user-1234"
    assert request.metadata == {"team": "docs"}


def test_image_parts() -> None:
    message = to_domain(parse("image_input.json")).messages[0]

    text, image = message.content
    assert text == TextPart("What's in this image?")
    assert isinstance(image, ImagePart)
    assert image.detail == "high"
    assert image.url.startswith("https://upload.wikimedia.org/")


def test_tool_turn() -> None:
    request = to_domain(parse("tool_result_turn.json"))

    _, assistant, tool = request.messages
    assert assistant.role is Role.ASSISTANT
    assert assistant.content == ()
    assert assistant.tool_calls == (
        ToolCall(
            id="call_abc123", name="get_current_weather", arguments='{"location": "Boston, MA"}'
        ),
    )
    assert tool.role is Role.TOOL
    assert tool.tool_call_id == "call_abc123"
    assert request.tool_choice == ForcedTool("get_current_weather")
    assert request.tools[0].name == "get_current_weather"


def test_tool_definitions() -> None:
    request = to_domain(parse("tools.json"))

    (tool,) = request.tools
    assert tool.description == "Get the current weather in a given location"
    assert tool.parameters is not None
    assert tool.parameters["required"] == ["location"]
    assert request.tool_choice == "auto"
    assert request.parallel_tool_calls is True


def test_response_formats() -> None:
    assert to_domain(minimal()).response_format is None
    assert to_domain(minimal(response_format={"type": "text"})).response_format is None
    assert to_domain(parse("json_mode.json")).response_format == JsonObjectFormat()

    structured = to_domain(parse("structured_output.json")).response_format
    assert isinstance(structured, JsonSchemaFormat)
    assert structured.name == "calendar_event"
    assert structured.strict is True
    assert structured.schema is not None
    assert structured.schema["additionalProperties"] is False


@pytest.mark.parametrize(
    ("stop", "expected"), [(None, ()), ("END", ("END",)), (["a", "b"], ("a", "b"))]
)
def test_stop_is_always_a_tuple(stop: Any, expected: tuple[str, ...]) -> None:
    assert to_domain(minimal(stop=stop)).stop == expected


def test_max_tokens_falls_back_to_the_old_name() -> None:
    assert to_domain(minimal(max_tokens=77)).max_tokens == 77
    assert to_domain(minimal()).max_tokens is None


def test_assistant_refusal_in_history_becomes_text() -> None:
    request = minimal(
        messages=[
            {"role": "user", "content": "do something bad"},
            {"role": "assistant", "refusal": "I can't help with that."},
        ]
    )

    assistant = to_domain(request).messages[1]

    assert assistant.text == "I can't help with that."


def test_system_text_parts() -> None:
    request = minimal(
        messages=[
            {
                "role": "system",
                "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}],
            },
            {"role": "user", "content": "hi"},
        ]
    )

    assert to_domain(request).messages[0].content == (TextPart("a"), TextPart("b"))


# --- outbound -------------------------------------------------------------------------------


def test_every_finish_reason_has_a_wire_value() -> None:
    assert set(FINISH_REASONS) == set(FinishReason)


def test_completion_matches_the_openai_sdk_type() -> None:
    result = ChatResult(
        model="gpt-4o-2024-08-06",
        content="Hello!",
        finish_reason=FinishReason.STOP,
        usage=Usage(19, 10),
        provider_response_id="chatcmpl-provider",
    )

    completion = to_chat_completion(result, id="chatcmpl-gw1", created=1_700_000_000)
    body = completion.model_dump(mode="json")

    # The official SDK's own model accepts it: what an SDK user will receive.
    parsed = sdk.ChatCompletion.model_validate(body)
    assert parsed.id == "chatcmpl-gw1"  # the gateway's id, not the provider's
    assert parsed.choices[0].message.content == "Hello!"
    assert parsed.choices[0].finish_reason == "stop"
    assert parsed.usage is not None
    assert parsed.usage.total_tokens == 29


def test_completion_with_tool_calls() -> None:
    result = ChatResult(
        model="m",
        content=None,
        finish_reason=FinishReason.TOOL_CALLS,
        usage=Usage(5, 5),
        tool_calls=(ToolCall(id="call_1", name="lookup", arguments='{"q": "x"}'),),
    )

    body = to_chat_completion(result, id="c", created=0).model_dump(mode="json")

    parsed = sdk.ChatCompletion.model_validate(body)
    call = parsed.choices[0].message.tool_calls[0]  # type: ignore[index]
    assert call.id == "call_1"
    assert call.function.name == "lookup"  # type: ignore[union-attr]
    assert parsed.choices[0].finish_reason == "tool_calls"


def test_plain_completion_has_no_tool_calls() -> None:
    result = ChatResult(model="m", content="x", finish_reason=FinishReason.STOP, usage=Usage(1, 1))

    message = to_chat_completion(result, id="c", created=0).choices[0].message

    assert message.tool_calls is None


def chunks(chunk: ChatChunk, *, first: bool = False) -> list[dict[str, Any]]:
    wire = to_chat_completion_chunks(chunk, id="c1", created=5, model="m", first=first)
    bodies = [w.model_dump(mode="json") for w in wire]
    for body in bodies:
        sdk.ChatCompletionChunk.model_validate(body)
    return bodies


def test_first_chunk_carries_the_role() -> None:
    (body,) = chunks(ChatChunk(content=""), first=True)

    assert body["choices"][0]["delta"]["role"] == "assistant"
    assert body["choices"][0]["delta"]["content"] == ""


def test_content_chunk() -> None:
    (body,) = chunks(ChatChunk(content="Hel"))

    assert body["choices"][0]["delta"]["content"] == "Hel"
    assert body["choices"][0]["delta"]["role"] is None
    assert body["choices"][0]["finish_reason"] is None


def test_tool_call_delta_chunks() -> None:
    (start,) = chunks(
        ChatChunk(tool_calls=(ToolCallDelta(index=0, id="call_1", name="f", arguments=""),))
    )
    (more,) = chunks(ChatChunk(tool_calls=(ToolCallDelta(index=0, arguments='{"a"'),)))

    assert start["choices"][0]["delta"]["tool_calls"][0]["type"] == "function"
    assert start["choices"][0]["delta"]["tool_calls"][0]["function"]["name"] == "f"
    assert more["choices"][0]["delta"]["tool_calls"][0]["type"] is None
    assert more["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"] == '{"a"'


def test_finish_and_usage_together_become_two_chunks() -> None:
    finish, usage = chunks(ChatChunk(finish_reason=FinishReason.LENGTH, usage=Usage(3, 4)))

    assert finish["choices"][0]["finish_reason"] == "length"
    assert finish["usage"] is None
    assert usage["choices"] == []
    assert usage["usage"] == {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7}


def test_refusal_chunk() -> None:
    (body,) = chunks(ChatChunk(refusal="no"))

    assert body["choices"][0]["delta"]["refusal"] == "no"


def test_empty_chunk_produces_nothing() -> None:
    assert chunks(ChatChunk()) == []


def test_tool_result_content_is_kept_verbatim() -> None:
    request = to_domain(parse("tool_result_turn.json"))

    assert json.loads(request.messages[2].text) == {"temperature": 22, "unit": "celsius"}
