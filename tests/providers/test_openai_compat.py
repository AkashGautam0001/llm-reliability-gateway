"""The OpenAI-format helpers: request bodies, response parsing, error mapping."""

import json
from datetime import UTC, datetime
from typing import Any

import httpx2
import pytest

from gateway.domain import (
    ChatRequest,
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
    ToolSpec,
    Usage,
)
from gateway.providers.openai_compat import (
    MAX_ERROR_MESSAGE_CHARS,
    chat_body,
    error_from_exception,
    error_from_response,
    parse_completion,
    parse_retry_after,
)
from gateway.schemas.chat import ChatCompletionRequest

USER = Message(role=Role.USER, content=(TextPart("hi"),))


def request(**options: Any) -> ChatRequest:
    return ChatRequest(model="fast", messages=(USER,), **options)


# --- request body -------------------------------------------------------------------------


def test_minimal_body_leaves_unset_options_out() -> None:
    body = chat_body(request(), model="mock-small")

    assert body == {"model": "mock-small", "messages": [{"role": "user", "content": "hi"}]}


def test_the_provider_model_replaces_the_alias() -> None:
    assert chat_body(request(), model="gpt-4o-mini")["model"] == "gpt-4o-mini"


def test_every_option_is_sent() -> None:
    body = chat_body(
        request(
            max_tokens=100,
            temperature=0.5,
            top_p=0.9,
            presence_penalty=0.1,
            frequency_penalty=0.2,
            stop=("END",),
            seed=7,
            parallel_tool_calls=False,
            user="u1",
            tools=(ToolSpec(name="f", parameters={"type": "object"}),),
            tool_choice=ForcedTool("f"),
            response_format=JsonObjectFormat(),
            metadata={"team": "a"},
        ),
        model="m",
    )

    assert body["max_completion_tokens"] == 100
    assert body["temperature"] == 0.5
    assert body["top_p"] == 0.9
    assert body["presence_penalty"] == 0.1
    assert body["frequency_penalty"] == 0.2
    assert body["stop"] == ["END"]
    assert body["seed"] == 7
    assert body["parallel_tool_calls"] is False
    assert body["user"] == "u1"
    assert body["tools"] == [
        {"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}
    ]
    assert body["tool_choice"] == {"type": "function", "function": {"name": "f"}}
    assert body["response_format"] == {"type": "json_object"}
    assert "metadata" not in body  # the gateway's own bookkeeping, not forwarded


def test_tool_choice_strings_and_json_schema() -> None:
    body = chat_body(
        request(
            tool_choice="required",
            response_format=JsonSchemaFormat(name="ev", schema={"type": "object"}, strict=True),
        ),
        model="m",
    )

    assert body["tool_choice"] == "required"
    assert body["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "ev", "schema": {"type": "object"}, "strict": True},
    }


def test_streaming_always_asks_for_usage() -> None:
    body = chat_body(request(), model="m", stream=True)

    assert body["stream"] is True
    assert body["stream_options"] == {"include_usage": True}


def test_message_shapes() -> None:
    messages = (
        Message(role=Role.SYSTEM, content=(TextPart("be brief"),), name="cfg"),
        Message(
            role=Role.USER,
            content=(TextPart("what is"), ImagePart("data:image/png;base64,AA", "low")),
        ),
        Message(role=Role.ASSISTANT, tool_calls=(ToolCall(id="c1", name="f", arguments="{}"),)),
        Message(role=Role.TOOL, content=(TextPart("42"),), tool_call_id="c1"),
        Message(role=Role.TOOL, tool_call_id="c2"),  # an empty tool result
    )

    sent = chat_body(ChatRequest(model="fast", messages=messages), model="m")["messages"]

    assert sent[0] == {"role": "system", "content": "be brief", "name": "cfg"}
    assert sent[1]["content"] == [
        {"type": "text", "text": "what is"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA", "detail": "low"}},
    ]
    assert sent[2] == {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
        ],
    }
    assert sent[3] == {"role": "tool", "content": "42", "tool_call_id": "c1"}
    assert sent[4]["content"] == ""


def test_body_is_a_valid_openai_request() -> None:
    """What we send upstream passes our own (strict) OpenAI request schema."""
    body = chat_body(
        request(tools=(ToolSpec(name="f", description="d", strict=True),), tool_choice="auto"),
        model="m",
    )

    ChatCompletionRequest.model_validate(json.loads(json.dumps(body)))


# --- parsing --------------------------------------------------------------------------------


def completion(**overrides: Any) -> bytes:
    body: dict[str, Any] = {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1,
        "model": "mock-small-2024",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "hello"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
        "service_tier": "default",  # a field we don't model: must be ignored, not rejected
    }
    body.update(overrides)
    return json.dumps(body).encode()


def test_parse_completion() -> None:
    result = parse_completion(completion(), provider="mock")

    assert result.content == "hello"
    assert result.model == "mock-small-2024"
    assert result.finish_reason is FinishReason.STOP
    assert result.usage.total_tokens == 4
    assert result.provider_response_id == "chatcmpl-1"
    assert result.tool_calls == ()


def test_cached_prompt_tokens_are_read_from_the_details() -> None:
    usage = {
        "prompt_tokens": 2000,
        "completion_tokens": 10,
        "total_tokens": 2010,
        "prompt_tokens_details": {"cached_tokens": 1536, "audio_tokens": 0},
    }

    result = parse_completion(completion(usage=usage), provider="openai")

    assert result.usage == Usage(2000, 10, cached_input_tokens=1536)
    assert parse_completion(completion(), provider="openai").usage.cached_input_tokens == 0


def test_parse_tool_calls_with_names_we_would_never_accept_from_a_client() -> None:
    choice = {
        "index": 0,
        "message": {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "a name with spaces", "arguments": "{}"},
                    "extra": "ignored",
                }
            ],
        },
        "finish_reason": "tool_calls",
    }

    result = parse_completion(completion(choices=[choice]), provider="mock")

    assert result.tool_calls == (ToolCall(id="c1", name="a name with spaces", arguments="{}"),)


@pytest.mark.parametrize(
    ("content", "reason"),
    [
        (b'{"id": "x", "choi', "Unparseable"),
        (b"<html>", "Unparseable"),
        (completion(choices=[]), "no choices"),
        (completion(usage=None), "no usage"),
        (completion(choices=[{"index": 0, "message": {}, "finish_reason": "odd"}]), "Unparseable"),
    ],
    ids=["truncated", "html", "no-choices", "no-usage", "bad-shape"],
)
def test_unusable_completion_is_malformed(content: bytes, reason: str) -> None:
    with pytest.raises(ProviderError) as exc_info:
        parse_completion(content, provider="mock")

    assert exc_info.value.category is ErrorCategory.MALFORMED
    assert reason in exc_info.value.message


# --- Retry-After ----------------------------------------------------------------------------

NOW = datetime(2026, 12, 9, 12, 0, 0, tzinfo=UTC)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, None),
        ("2", 2.0),
        ("0.5", 0.5),
        ("-3", 0.0),
        ("Wed, 09 Dec 2026 12:00:30 GMT", 30.0),
        ("Wed, 09 Dec 2026 11:00:00 GMT", 0.0),  # already past
        ("soon", None),
        ("inf", None),
        ("nan", None),
    ],
)
def test_parse_retry_after(value: str | None, expected: float | None) -> None:
    assert parse_retry_after(value, now=NOW) == expected


def test_parse_retry_after_uses_the_real_clock_by_default() -> None:
    assert parse_retry_after("Thu, 01 Jan 2099 00:00:00 GMT") is not None


# --- error mapping --------------------------------------------------------------------------


def error_for(
    status: int, body: Any = None, headers: dict[str, str] | None = None
) -> ProviderError:
    if body is None or isinstance(body, bytes):
        response = httpx2.Response(status, content=body or b"", headers=headers)
    else:
        response = httpx2.Response(status, json=body, headers=headers)
    return error_from_response(response, provider="mock")


@pytest.mark.parametrize(
    ("status", "category"),
    [
        (400, ErrorCategory.BAD_REQUEST),
        (404, ErrorCategory.BAD_REQUEST),
        (422, ErrorCategory.BAD_REQUEST),
        (401, ErrorCategory.AUTH),
        (402, ErrorCategory.AUTH),
        (403, ErrorCategory.AUTH),
        (408, ErrorCategory.TIMEOUT),
        (429, ErrorCategory.RATE_LIMITED),
        (500, ErrorCategory.SERVER),
        (502, ErrorCategory.SERVER),
        (503, ErrorCategory.SERVER),
        (504, ErrorCategory.SERVER),
        (302, ErrorCategory.MALFORMED),
    ],
)
def test_status_categories(status: int, category: ErrorCategory) -> None:
    error = error_for(status)

    assert error.category is category
    assert error.status == status
    assert error.provider == "mock"


@pytest.mark.parametrize("code", ["content_policy_violation", "content_filter"])
def test_content_policy_is_recognised_by_its_code(code: str) -> None:
    body = {"error": {"message": "flagged", "type": "invalid_request_error", "code": code}}

    error = error_for(400, body)

    assert error.category is ErrorCategory.CONTENT_POLICY
    assert error.message == "flagged"


def test_retry_after_is_read_from_any_error() -> None:
    assert error_for(429, headers={"retry-after": "3"}).retry_after_s == 3.0
    assert error_for(503, headers={"retry-after": "1"}).retry_after_s == 1.0
    assert error_for(500).retry_after_s is None


@pytest.mark.parametrize(
    ("status", "body", "message"),
    [
        (404, {"error": {"message": "model not found", "code": None}}, "model not found"),
        (502, {"error": "a string, not an object"}, "Bad Gateway"),
        (502, {"error": {"message": 42}}, "Bad Gateway"),
        (502, [1, 2], "Bad Gateway"),
        (502, b"<html>upstream down</html>", "Bad Gateway"),
    ],
    ids=["openai-body", "error-is-string", "message-not-string", "json-array", "html"],
)
def test_error_message_falls_back_to_the_reason_phrase(
    status: int, body: Any, message: str
) -> None:
    assert error_for(status, body).message == message


def test_error_without_reason_phrase() -> None:
    assert error_for(599).message == "HTTP 599"


def test_long_error_messages_are_truncated() -> None:
    error = error_for(400, {"error": {"message": "x" * 10_000}})

    assert len(error.message) == MAX_ERROR_MESSAGE_CHARS


@pytest.mark.parametrize(
    ("exc", "category"),
    [
        (httpx2.ReadTimeout("read timed out"), ErrorCategory.TIMEOUT),
        (httpx2.ConnectTimeout("connect timed out"), ErrorCategory.TIMEOUT),
        (httpx2.PoolTimeout("pool full"), ErrorCategory.TIMEOUT),
        (httpx2.ConnectError("refused"), ErrorCategory.CONNECTION),
        (httpx2.ReadError("reset"), ErrorCategory.CONNECTION),
        (httpx2.RemoteProtocolError("closed mid-body"), ErrorCategory.CONNECTION),
        (httpx2.DecodingError("bad gzip"), ErrorCategory.MALFORMED),
    ],
)
def test_exception_categories(exc: httpx2.RequestError, category: ErrorCategory) -> None:
    error = error_from_exception(exc, provider="mock")

    assert error.category is category
    assert error.status is None
    assert error.message.startswith(type(exc).__name__)


@pytest.mark.parametrize(
    ("exc", "limit"),
    [
        (httpx2.ConnectTimeout("slow"), "connect"),
        (httpx2.PoolTimeout("full"), "connect"),
        (httpx2.ReadTimeout("slow"), "read"),
        (httpx2.ConnectError("refused"), None),
    ],
)
def test_a_timeout_says_which_limit_was_hit(exc: httpx2.RequestError, limit: str | None) -> None:
    assert error_from_exception(exc, provider="mock").timeout == limit
