"""The wire schemas: real OpenAI payloads parse, and bad ones fail with errors that say why."""

import json
from pathlib import Path
from typing import Any

import httpx2
import openai
import pytest
from pydantic import ValidationError

from gateway.schemas.chat import (
    ChatCompletion,
    ChatCompletionChunk,
    ChatCompletionRequest,
    JsonSchemaFormat,
    JsonSchemaSpec,
    NamedToolChoice,
)
from gateway.schemas.messages import (
    AssistantMessage,
    DeveloperMessage,
    ImagePart,
    SystemMessage,
    TextPart,
    ToolMessage,
    UserMessage,
    text_of,
)

FIXTURES = Path(__file__).parents[1] / "fixtures" / "openai"
REQUESTS = sorted((FIXTURES / "requests").glob("*.json"))


def load(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def minimal(**extra: Any) -> dict[str, Any]:
    return {"model": "fast", "messages": [{"role": "user", "content": "hi"}], **extra}


def errors_of(payload: dict[str, Any]) -> list[dict[str, Any]]:
    with pytest.raises(ValidationError) as exc_info:
        ChatCompletionRequest.model_validate(payload)
    return [dict(e) for e in exc_info.value.errors()]


# --- documented payloads parse -------------------------------------------------------------


@pytest.mark.parametrize("path", REQUESTS, ids=lambda p: p.stem)
def test_documented_request_parses_and_round_trips(path: Path) -> None:
    payload = load(path)

    request = ChatCompletionRequest.model_validate(payload)

    # Dumping (without unset defaults) gives back exactly what the client sent.
    assert request.model_dump(mode="json", exclude_unset=True) == payload


def test_fixture_set_is_not_empty() -> None:
    assert len(REQUESTS) >= 8


def test_roles_pick_their_own_models() -> None:
    request = ChatCompletionRequest.model_validate(
        load(FIXTURES / "requests" / "tool_result_turn.json")
    )

    user, assistant, tool = request.messages
    assert isinstance(user, UserMessage)
    assert isinstance(assistant, AssistantMessage)
    assert isinstance(tool, ToolMessage)
    assert assistant.tool_calls is not None
    assert assistant.tool_calls[0].function.name == "get_current_weather"
    assert tool.tool_call_id == "call_abc123"
    assert isinstance(request.tool_choice, NamedToolChoice)


def test_content_parts_pick_their_own_models() -> None:
    request = ChatCompletionRequest.model_validate(load(FIXTURES / "requests" / "image_input.json"))

    message = request.messages[0]
    assert isinstance(message, UserMessage)
    assert isinstance(message.content, list)
    text, image = message.content
    assert isinstance(text, TextPart)
    assert isinstance(image, ImagePart)
    assert image.image_url.detail == "high"


def test_system_and_developer_roles() -> None:
    basic = ChatCompletionRequest.model_validate(load(FIXTURES / "requests" / "basic.json"))
    params = ChatCompletionRequest.model_validate(
        load(FIXTURES / "requests" / "system_and_params.json")
    )

    assert isinstance(basic.messages[0], DeveloperMessage)
    assert isinstance(params.messages[0], SystemMessage)


def test_structured_output_schema_round_trips_under_its_wire_name() -> None:
    request = ChatCompletionRequest.model_validate(
        load(FIXTURES / "requests" / "structured_output.json")
    )

    assert isinstance(request.response_format, JsonSchemaFormat)
    spec = request.response_format.json_schema
    assert spec.schema_ is not None
    assert spec.schema_["required"] == ["name", "date", "participants"]
    dumped = spec.model_dump(exclude_none=True)
    assert "schema" in dumped
    assert "schema_" not in dumped


def test_json_schema_spec_accepts_the_python_name_too() -> None:
    spec = JsonSchemaSpec(name="event", schema_={"type": "object"})

    assert spec.model_dump(exclude_none=True) == {"name": "event", "schema": {"type": "object"}}


def test_completion_response_parses() -> None:
    completion = ChatCompletion.model_validate(load(FIXTURES / "responses" / "completion.json"))

    assert completion.choices[0].message.content == "Hello! How can I assist you today?"
    assert completion.choices[0].finish_reason == "stop"
    assert completion.usage is not None
    assert completion.usage.total_tokens == 29


def test_tool_call_response_parses() -> None:
    completion = ChatCompletion.model_validate(
        load(FIXTURES / "responses" / "tool_call_completion.json")
    )

    choice = completion.choices[0]
    assert choice.finish_reason == "tool_calls"
    assert choice.message.content is None
    assert choice.message.tool_calls is not None
    assert json.loads(choice.message.tool_calls[0].function.arguments) == {"location": "Boston, MA"}


def test_stream_chunks_parse() -> None:
    lines = (FIXTURES / "responses" / "chunks.jsonl").read_text(encoding="utf-8").splitlines()

    chunks = [ChatCompletionChunk.model_validate_json(line) for line in lines]

    text = "".join(c.choices[0].delta.content or "" for c in chunks if c.choices)
    assert text == "Hello"
    usage_chunk = chunks[3]
    assert usage_chunk.choices == []
    assert usage_chunk.usage is not None
    first_tool_delta = chunks[4].choices[0].delta.tool_calls
    assert first_tool_delta is not None
    assert first_tool_delta[0].id == "call_DdmO9pD3xa9XTPNJ32zg2hcA"
    assert chunks[-1].choices[0].finish_reason == "tool_calls"


# --- what the real SDK sends parses --------------------------------------------------------


def capture_sdk_bodies(call: Any) -> list[dict[str, Any]]:
    """Run ``call(client)`` against a fake transport and return the JSON bodies it sent."""
    bodies: list[dict[str, Any]] = []
    reply = load(FIXTURES / "responses" / "completion.json")

    def handler(request: httpx2.Request) -> httpx2.Response:
        bodies.append(json.loads(request.content))
        return httpx2.Response(200, json=reply)

    http_client = httpx2.Client(transport=httpx2.MockTransport(handler))
    client = openai.OpenAI(
        base_url="http://fake/v1", api_key="test-key", http_client=http_client, max_retries=0
    )
    with http_client:
        call(client)
    return bodies


def test_bodies_built_by_the_openai_sdk_parse() -> None:
    def calls(client: openai.OpenAI) -> None:
        client.chat.completions.create(model="fast", messages=[{"role": "user", "content": "hi"}])
        client.chat.completions.create(
            model="fast",
            messages=[
                {"role": "system", "content": "be brief"},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "what is this?"},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                    ],
                },
            ],
            temperature=0.2,
            max_completion_tokens=50,
            stop=["END"],
            seed=7,
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "lookup",
                        "parameters": {"type": "object", "properties": {}},
                    },
                }
            ],
            tool_choice="required",
            response_format={"type": "json_object"},
        )

    bodies = capture_sdk_bodies(calls)

    assert len(bodies) == 2
    for body in bodies:
        ChatCompletionRequest.model_validate(body)


# --- invalid payloads fail clearly ---------------------------------------------------------


def test_missing_messages() -> None:
    (error,) = errors_of({"model": "fast"})

    assert error["type"] == "missing"
    assert error["loc"] == ("messages",)


def test_empty_messages() -> None:
    (error,) = errors_of(minimal(messages=[]))

    assert error["type"] == "too_short"
    assert error["loc"] == ("messages",)


def test_empty_model() -> None:
    (error,) = errors_of(minimal(model=""))

    assert error["loc"] == ("model",)


def test_unknown_role_names_the_allowed_ones() -> None:
    (error,) = errors_of(minimal(messages=[{"role": "robot", "content": "beep"}]))

    assert error["type"] == "union_tag_invalid"
    assert error["loc"] == ("messages", 0)
    assert "'robot'" in error["msg"]
    assert "'tool'" in error["msg"]


def test_unsupported_parameter_is_named_not_ignored() -> None:
    (error,) = errors_of(minimal(logit_bias={"50256": -100}))

    assert error["type"] == "extra_forbidden"
    assert error["loc"] == ("logit_bias",)


def test_typo_inside_a_message_is_caught() -> None:
    errors = errors_of(minimal(messages=[{"role": "user", "contnet": "hi"}]))

    # Only the user model is tried (the role picks it), so both problems name its fields.
    found = {(e["loc"], e["type"]) for e in errors}
    assert found == {
        (("messages", 0, "user", "content"), "missing"),
        (("messages", 0, "user", "contnet"), "extra_forbidden"),
    }


@pytest.mark.parametrize("temperature", [-0.1, 2.1])
def test_temperature_out_of_range(temperature: float) -> None:
    (error,) = errors_of(minimal(temperature=temperature))

    assert error["loc"] == ("temperature",)
    assert error["type"] in {"greater_than_equal", "less_than_equal"}


def test_tool_message_needs_tool_call_id() -> None:
    messages = [{"role": "tool", "content": "22C"}]

    (error,) = errors_of(minimal(messages=messages))

    assert error["type"] == "missing"
    assert error["loc"] == ("messages", 0, "tool", "tool_call_id")


def test_empty_assistant_message() -> None:
    messages = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": None}]

    (error,) = errors_of(minimal(messages=messages))

    assert error["loc"] == ("messages", 1, "assistant")
    assert "needs content, tool_calls or refusal" in error["msg"]


def test_assistant_with_only_a_refusal_is_fine() -> None:
    message = AssistantMessage(role="assistant", refusal="I can't help with that.")

    assert message.content is None


def test_more_than_one_choice_is_refused() -> None:
    (error,) = errors_of(minimal(n=2))

    assert error["loc"] == ("n",)
    assert error["type"] == "literal_error"


@pytest.mark.parametrize("name", ["get weather", "", "x" * 65, "café"])
def test_bad_function_name(name: str) -> None:
    tools = [{"type": "function", "function": {"name": name}}]

    (error,) = errors_of(minimal(tools=tools))

    assert error["loc"] == ("tools", 0, "function", "name")
    assert error["type"] == "string_pattern_mismatch"


def test_unknown_response_format_type() -> None:
    (error,) = errors_of(minimal(response_format={"type": "yaml"}))

    assert error["type"] == "union_tag_invalid"
    assert error["loc"] == ("response_format",)


def test_system_message_cannot_carry_an_image() -> None:
    image = {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}
    messages = [{"role": "system", "content": [image]}, {"role": "user", "content": "hi"}]

    errors = errors_of(minimal(messages=messages))

    assert all(e["loc"][:3] == ("messages", 0, "system") for e in errors)


@pytest.mark.parametrize(
    "stop", [[], ["a", "b", "c", "d", "e"]], ids=["empty-list", "five-sequences"]
)
def test_stop_list_must_hold_one_to_four(stop: list[str]) -> None:
    errors = errors_of(minimal(stop=stop))

    assert all(e["loc"][0] == "stop" for e in errors)


def test_bad_tool_choice_string() -> None:
    errors = errors_of(minimal(tool_choice="always"))

    assert all(e["loc"][0] == "tool_choice" for e in errors)


# --- helpers ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ({}, None),
        ({"max_tokens": 100}, 100),
        ({"max_completion_tokens": 50}, 50),
        ({"max_tokens": 100, "max_completion_tokens": 50}, 50),
    ],
)
def test_token_limit_prefers_the_newer_name(payload: dict[str, Any], expected: int | None) -> None:
    assert ChatCompletionRequest.model_validate(minimal(**payload)).token_limit() == expected


def test_text_of() -> None:
    image = ImagePart.model_validate(
        {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}
    )
    parts = [TextPart(type="text", text="what is "), image, TextPart(type="text", text="this?")]

    assert text_of(None) == ""
    assert text_of("plain") == "plain"
    assert text_of(parts) == "what is this?"
