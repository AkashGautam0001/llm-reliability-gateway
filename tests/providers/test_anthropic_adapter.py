"""AnthropicProvider: OpenAI-shaped requests in, Anthropic's Messages API out, and back.

No network. Golden files pin the translation (``tests/fixtures/anthropic/requests/`` is
what each ``tests/fixtures/openai/requests/`` file must become); recorded responses and
errors are replayed through ``httpx2.MockTransport``. All fixtures follow Anthropic's
documented formats.
"""

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx2
import openai
import pytest
from fastapi import FastAPI
from pydantic import SecretStr

from gateway.api.convert import to_domain
from gateway.api.dependencies import get_providers
from gateway.domain import (
    ChatRequest,
    ChatResult,
    ErrorCategory,
    FinishReason,
    ForcedTool,
    ImagePart,
    JsonObjectFormat,
    Message,
    ProviderError,
    Role,
    TextPart,
    ToolCall,
    ToolChoice,
    ToolSpec,
)
from gateway.main import create_app
from gateway.providers import MissingAPIKeyError, Provider
from gateway.providers.anthropic import (
    AnthropicProvider,
    UntranslatableRequestError,
    messages_body,
    parse_message,
)
from gateway.providers.openai import OpenAIProvider
from gateway.schemas.chat import ChatCompletionRequest
from gateway.settings import AnthropicSettings, OpenAISettings, Settings
from tests.replay import FIXTURES, Replay, load

ANTHROPIC = FIXTURES / "anthropic"
KEY = "sk-ant-test-0123456789abcdef"
SETTINGS = AnthropicSettings(api_key=SecretStr(KEY))
MODEL = "claude-sonnet-5-5"


def user(text: str) -> Message:
    return Message(role=Role.USER, content=(TextPart(text),))


def request(*messages: Message, **options: Any) -> ChatRequest:
    return ChatRequest(model="fast", messages=messages or (user("hi"),), **options)


def body(req: ChatRequest) -> dict[str, Any]:
    """The translated body, as JSON would carry it (tuples become lists)."""
    out: dict[str, Any] = json.loads(
        json.dumps(messages_body(req, model=MODEL, default_max_tokens=4096))
    )
    return out


async def call(replay: Replay, req: ChatRequest | None = None) -> ChatResult:
    async with replay.client() as client:
        provider: Provider = AnthropicProvider(client, SETTINGS)
        return await provider.complete(req or request(), model=MODEL)


async def fails(replay: Replay, req: ChatRequest | None = None) -> ProviderError:
    with pytest.raises(ProviderError) as exc_info:
        await call(replay, req)
    return exc_info.value


# --- request translation: golden files ---------------------------------------------------

GOLDEN = sorted(p.stem for p in (ANTHROPIC / "requests").glob("*.json"))


@pytest.mark.parametrize("name", GOLDEN)
def test_openai_request_becomes_anthropic_request(name: str) -> None:
    wire = ChatCompletionRequest.model_validate_json(
        (FIXTURES / "openai" / "requests" / f"{name}.json").read_bytes()
    )

    assert body(to_domain(wire)) == load(ANTHROPIC / "requests" / f"{name}.json")


@pytest.mark.parametrize("name", ["json_mode", "structured_output"])
def test_response_format_is_refused_not_ignored(name: str) -> None:
    """Answering in prose when the client asked for JSON would break the client silently."""
    wire = ChatCompletionRequest.model_validate_json(
        (FIXTURES / "openai" / "requests" / f"{name}.json").read_bytes()
    )

    with pytest.raises(UntranslatableRequestError, match="response_format"):
        body(to_domain(wire))


# --- request translation: the rules ------------------------------------------------------


def test_system_messages_anywhere_become_one_system_prompt() -> None:
    sent = body(
        request(
            Message(role=Role.SYSTEM, content=(TextPart("Be brief."),)),
            user("hi"),
            Message(role=Role.SYSTEM, content=(TextPart("Answer in French."),)),
            Message(role=Role.SYSTEM, content=()),
        )
    )

    assert sent["system"] == "Be brief.\n\nAnswer in French."
    assert [turn["role"] for turn in sent["messages"]] == ["user"]


def test_consecutive_turns_with_one_role_are_merged() -> None:
    sent = body(request(user("one"), user("two"), user("")))

    assert sent["messages"] == [
        {
            "role": "user",
            "content": [{"type": "text", "text": "one"}, {"type": "text", "text": "two"}],
        }
    ]


def test_parallel_tool_results_share_one_user_turn() -> None:
    calls = (ToolCall("toolu_1", "weather", '{"city": "Paris"}'), ToolCall("toolu_2", "time", ""))
    sent = body(
        request(
            user("weather and time in Paris?"),
            Message(role=Role.ASSISTANT, content=(TextPart("Checking."),), tool_calls=calls),
            Message(role=Role.TOOL, content=(TextPart("18C"),), tool_call_id="toolu_1"),
            Message(role=Role.TOOL, content=(), tool_call_id="toolu_2"),
            user("thanks"),
        )
    )

    assert sent["messages"][1:] == [
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Checking."},
                {
                    "type": "tool_use",
                    "id": "toolu_1",
                    "name": "weather",
                    "input": {"city": "Paris"},
                },
                {"type": "tool_use", "id": "toolu_2", "name": "time", "input": {}},
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "toolu_1", "content": "18C"},
                {"type": "tool_result", "tool_use_id": "toolu_2"},  # empty: content left out
                {"type": "text", "text": "thanks"},
            ],
        },
    ]


@pytest.mark.parametrize("arguments", ["{not json", "[1, 2]", '"text"'])
def test_tool_arguments_must_be_a_json_object(arguments: str) -> None:
    assistant = Message(role=Role.ASSISTANT, tool_calls=(ToolCall("toolu_1", "f", arguments),))

    with pytest.raises(UntranslatableRequestError, match="'toolu_1' has arguments"):
        body(request(user("hi"), assistant))


def test_images() -> None:
    image = Message(
        role=Role.USER,
        content=(
            ImagePart("data:image/png;base64,iVBORw0KGgo=", detail="low"),
            ImagePart("https://example.com/cat.jpg"),
        ),
    )

    assert body(request(image))["messages"][0]["content"] == [
        {
            "type": "image",
            "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="},
        },
        {"type": "image", "source": {"type": "url", "url": "https://example.com/cat.jpg"}},
    ]


@pytest.mark.parametrize("url", ["data:image/png,rawbytes", "ftp://example.com/cat.jpg"])
def test_unusable_image_urls(url: str) -> None:
    with pytest.raises(UntranslatableRequestError, match="images must be"):
        body(request(Message(role=Role.USER, content=(ImagePart(url),))))


def test_defaults_and_dropped_options() -> None:
    sent = body(
        request(presence_penalty=0.5, frequency_penalty=0.5, seed=7, metadata={"team": "docs"})
    )

    assert sent == {
        "model": MODEL,
        "max_tokens": 4096,  # required by Anthropic: the configured default
        "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
    }


def test_tool_without_parameters_gets_an_empty_schema() -> None:
    sent = body(request(tools=(ToolSpec(name="ping", strict=True),)))

    assert sent["tools"] == [{"name": "ping", "input_schema": {"type": "object", "properties": {}}}]


@pytest.mark.parametrize(
    ("choice", "parallel", "expected"),
    [
        (None, None, None),
        (None, True, None),
        (None, False, {"type": "auto", "disable_parallel_tool_use": True}),
        ("auto", None, {"type": "auto"}),
        ("required", None, {"type": "any"}),
        ("required", False, {"type": "any", "disable_parallel_tool_use": True}),
        ("none", False, {"type": "none"}),
        (ForcedTool("ping"), None, {"type": "tool", "name": "ping"}),
    ],
)
def test_tool_choice(
    choice: ToolChoice | None, parallel: bool | None, expected: dict[str, Any] | None
) -> None:
    sent = body(
        request(tools=(ToolSpec(name="ping"),), tool_choice=choice, parallel_tool_calls=parallel)
    )

    assert sent.get("tool_choice") == expected


# --- what goes over the wire -------------------------------------------------------------


async def test_what_is_sent() -> None:
    replay = Replay(ANTHROPIC / "responses" / "message.json")

    await call(replay)

    (sent,) = replay.requests
    assert str(sent.url) == "https://api.anthropic.com/v1/messages"
    assert sent.headers["x-api-key"] == KEY
    assert sent.headers["anthropic-version"] == "2023-06-01"
    assert "authorization" not in sent.headers  # x-api-key, not Bearer
    assert replay.sent_json["model"] == MODEL


@pytest.mark.parametrize("key", [None, ""], ids=["missing", "empty"])
def test_a_key_is_required(key: str | None) -> None:
    settings = AnthropicSettings(api_key=None if key is None else SecretStr(key))

    with pytest.raises(MissingAPIKeyError, match="GATEWAY_ANTHROPIC__API_KEY"):
        AnthropicProvider(httpx2.AsyncClient(), settings)


def test_name_and_streaming_stub() -> None:
    provider = AnthropicProvider(httpx2.AsyncClient(), SETTINGS)

    assert provider.name == "anthropic"
    with pytest.raises(NotImplementedError, match=r"AnthropicProvider\.stream\(\) arrives in T32"):
        provider.stream(request(), model=MODEL)


async def test_untranslatable_request_is_refused_before_sending() -> None:
    replay = Replay(ANTHROPIC / "responses" / "message.json")

    error = await fails(replay, request(response_format=JsonObjectFormat()))

    assert error.category is ErrorCategory.BAD_REQUEST
    assert error.provider == "anthropic"
    assert "response_format" in error.message
    assert replay.requests == []


async def test_connection_failure() -> None:
    def refuse(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("connection refused", request=request)

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(refuse)) as client:
        with pytest.raises(ProviderError) as exc_info:
            await AnthropicProvider(client, SETTINGS).complete(request(), model=MODEL)

    assert exc_info.value.category is ErrorCategory.CONNECTION


# --- recorded responses ------------------------------------------------------------------


async def test_message() -> None:
    result = await call(Replay(ANTHROPIC / "responses" / "message.json"))

    assert result.content == "Hello! How can I help you today?"
    assert result.model == MODEL
    assert result.finish_reason is FinishReason.STOP
    assert (result.usage.input_tokens, result.usage.output_tokens) == (12, 10)
    assert result.provider_response_id == "msg_01XFDUDYJgAACzvnptvVoYEL"


async def test_tool_use() -> None:
    result = await call(Replay(ANTHROPIC / "responses" / "tool_use.json"))

    assert result.finish_reason is FinishReason.TOOL_CALLS
    assert result.content == "I'll check the current weather in Boston for you."
    (tool_call,) = result.tool_calls
    assert (tool_call.id, tool_call.name) == (
        "toolu_01A09q90qw90lq917835lq9",
        "get_current_weather",
    )
    # Back to OpenAI's form: arguments as JSON text.
    assert json.loads(tool_call.arguments) == {"location": "Boston, MA", "unit": "celsius"}


async def test_max_tokens() -> None:
    result = await call(Replay(ANTHROPIC / "responses" / "max_tokens.json"))

    assert result.finish_reason is FinishReason.LENGTH


async def test_refusal() -> None:
    result = await call(Replay(ANTHROPIC / "responses" / "refusal.json"))

    assert result.finish_reason is FinishReason.CONTENT_FILTER
    assert result.content is None


async def test_cached_tokens_count_as_input_and_thinking_is_not_relayed() -> None:
    result = await call(Replay(ANTHROPIC / "responses" / "cached_thinking.json"))

    assert result.usage.input_tokens == 20 + 1000 + 3000  # OpenAI's meaning: all of it
    assert result.usage.output_tokens == 25
    assert result.content == "Paris. It has been the capital since 987."


def message(**overrides: Any) -> bytes:
    recorded = load(ANTHROPIC / "responses" / "message.json")
    return json.dumps({**recorded, **overrides}).encode()


@pytest.mark.parametrize(
    ("stop_reason", "expected"),
    [
        ("stop_sequence", FinishReason.STOP),
        ("model_context_window_exceeded", FinishReason.LENGTH),
    ],
)
def test_other_stop_reasons(stop_reason: str, expected: FinishReason) -> None:
    result = parse_message(message(stop_reason=stop_reason), provider="anthropic")

    assert result.finish_reason is expected


@pytest.mark.parametrize(
    ("content", "detail"),
    [
        (b"<html>oops</html>", "Unparseable message"),
        (message(usage=None), "Unparseable message"),
        (message(stop_reason="pause_turn"), "Unknown stop_reason 'pause_turn'"),
        (message(stop_reason=None), "Unknown stop_reason None"),
        (message(content=[{"type": "text", "text": 5}]), "Malformed text block"),
        (message(content=[{"type": "tool_use", "id": "t", "name": "f"}]), "Malformed tool_use"),
    ],
    ids=["not-json", "no-usage", "unknown-stop", "no-stop", "bad-text", "bad-tool-use"],
)
def test_malformed_responses(content: bytes, detail: str) -> None:
    with pytest.raises(ProviderError) as exc_info:
        parse_message(content, provider="anthropic")

    assert exc_info.value.category is ErrorCategory.MALFORMED
    assert exc_info.value.status == 200
    assert detail in exc_info.value.message


# --- recorded errors ---------------------------------------------------------------------

ERRORS = {
    "invalid_request_error": (ErrorCategory.BAD_REQUEST, 400, None),
    "authentication_error": (ErrorCategory.AUTH, 401, None),
    "billing_error": (ErrorCategory.AUTH, 402, None),
    "permission_error": (ErrorCategory.AUTH, 403, None),
    "not_found_error": (ErrorCategory.BAD_REQUEST, 404, None),
    "request_too_large": (ErrorCategory.BAD_REQUEST, 413, None),
    "rate_limit_error": (ErrorCategory.RATE_LIMITED, 429, 7.0),
    "api_error": (ErrorCategory.SERVER, 500, None),
    "overloaded_error": (ErrorCategory.SERVER, 529, None),
}


@pytest.mark.parametrize(("fixture", "expected"), ERRORS.items(), ids=ERRORS.keys())
async def test_recorded_error(
    fixture: str, expected: tuple[ErrorCategory, int, float | None]
) -> None:
    category, status, retry_after_s = expected
    path = ANTHROPIC / "errors" / f"{fixture}.json"
    recorded = load(path)

    error = await fails(Replay(path))

    assert error.category is category
    assert error.status == status
    assert error.provider == "anthropic"
    assert error.retry_after_s == retry_after_s
    assert error.upstream_request_id == recorded["headers"]["request-id"]
    assert error.message == recorded["body"]["error"]["message"]
    assert KEY not in repr(error)


# --- one client request, either provider -------------------------------------------------

OPENAI = OpenAISettings(api_key=SecretStr("sk-openai-test"))
RECORDED = {
    "openai": FIXTURES / "openai" / "responses" / "completion.json",
    "anthropic": ANTHROPIC / "responses" / "message.json",
}


@pytest.fixture(params=["openai", "anthropic"])
def upstream(request: pytest.FixtureRequest) -> str:
    provider: str = request.param
    return provider


@pytest.fixture
def settings(tmp_path: Path, upstream: str) -> Settings:
    """Both providers keyed; `fast` routes to the one under test."""
    routing = tmp_path / "routing.yaml"
    routing.write_text(
        "version: 1\naliases:\n  fast:\n    candidates:\n"
        f"      - {{ provider: {upstream}, model: {upstream}-model }}\n"
        f"models:\n  {upstream}:\n    {upstream}-model: {{ context_window: 200000 }}\n",
        encoding="utf-8",
    )
    return Settings(
        _env_file=None, env="test", openai=OPENAI, anthropic=SETTINGS, routing_config=routing
    )


@pytest.fixture
def replay(app: FastAPI, upstream: str) -> Iterator[Replay]:
    replay = Replay(RECORDED[upstream])
    client = replay.client()
    providers: dict[str, Provider] = {
        "openai": OpenAIProvider(client, OPENAI),
        "anthropic": AnthropicProvider(client, SETTINGS),
    }
    app.dependency_overrides[get_providers] = lambda: providers
    yield replay
    app.dependency_overrides.clear()


async def test_same_client_request_works_for_both_providers(
    client: httpx2.AsyncClient, replay: Replay, upstream: str
) -> None:
    sdk = openai.AsyncOpenAI(
        base_url="http://testserver/v1", api_key="gateway-key", http_client=client, max_retries=0
    )

    raw = await sdk.chat.completions.with_raw_response.create(
        model="fast",
        messages=[
            {"role": "system", "content": "Be friendly."},
            {"role": "user", "content": "Hello!"},
        ],
        max_tokens=50,
    )

    completion = raw.parse()
    assert raw.headers["x-gateway-provider"] == upstream
    assert completion.choices[0].message.content
    assert completion.choices[0].finish_reason == "stop"
    assert completion.usage is not None
    assert completion.usage.total_tokens > 0
    # Each upstream got the request in its own dialect.
    sent = replay.sent_json
    if upstream == "anthropic":
        assert sent["system"] == "Be friendly."
        assert sent["max_tokens"] == 50
    else:
        assert sent["messages"][0] == {"role": "system", "content": "Be friendly."}
        assert sent["max_completion_tokens"] == 50


async def test_lifespan_registers_anthropic_only_with_a_key() -> None:
    keyed = create_app(Settings(_env_file=None, env="test", anthropic=SETTINGS))
    unkeyed = create_app(Settings(_env_file=None, env="test"))

    async with keyed.router.lifespan_context(keyed):
        assert "anthropic" in keyed.state.providers
    async with unkeyed.router.lifespan_context(unkeyed):
        assert "anthropic" not in unkeyed.state.providers
