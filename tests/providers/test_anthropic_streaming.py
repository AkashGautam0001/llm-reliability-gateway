"""AnthropicProvider.stream(): Anthropic's named stream events, normalised to the same
``ChatChunk``s as OpenAI's stream, so one client parses both identically.

The ``.sse`` fixtures follow Anthropic's documented streaming format. The text and
tool-call recordings say the same thing as OpenAI's (``tests/fixtures/openai/streams``),
which is what the last tests compare.
"""

import json
from collections.abc import AsyncIterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx2
import openai
import pytest
from fastapi import FastAPI
from pydantic import SecretStr

from gateway.api.dependencies import get_providers
from gateway.domain import (
    ChatChunk,
    ChatRequest,
    ErrorCategory,
    FinishReason,
    JsonObjectFormat,
    Message,
    ProviderError,
    Role,
    TextPart,
    ToolCallDelta,
    Usage,
)
from gateway.providers.anthropic import AnthropicProvider, stream_chunks
from gateway.providers.openai import OpenAIProvider
from gateway.providers.sse import SSEEvent
from gateway.settings import AnthropicSettings, OpenAISettings, Settings
from tests.replay import FIXTURES, Replay, serving

STREAMS = FIXTURES / "anthropic" / "streams"
KEY = "sk-ant-test-0123456789abcdef"
SETTINGS = AnthropicSettings(api_key=SecretStr(KEY))
REQUEST = ChatRequest(model="fast", messages=(Message(role=Role.USER, content=(TextPart("hi"),)),))


async def stream(replay: Replay, request: ChatRequest = REQUEST) -> list[ChatChunk]:
    async with replay.client() as client:
        provider = AnthropicProvider(client, SETTINGS)
        return [chunk async for chunk in provider.stream(request, model="claude-sonnet-5-5")]


async def fails(
    replay: Replay, request: ChatRequest = REQUEST
) -> tuple[list[ChatChunk], ProviderError]:
    received: list[ChatChunk] = []
    with pytest.raises(ProviderError) as exc_info:
        async with replay.client() as client:
            async for chunk in AnthropicProvider(client, SETTINGS).stream(request, model="m"):
                received.append(chunk)
    return received, exc_info.value


def text(chunks: list[ChatChunk]) -> str:
    return "".join(c.content or "" for c in chunks)


# --- what is sent -------------------------------------------------------------------------


async def test_request() -> None:
    replay = Replay(STREAMS / "text.sse")

    await stream(replay)

    (sent,) = replay.requests
    assert str(sent.url) == "https://api.anthropic.com/v1/messages"
    assert sent.headers["x-api-key"] == KEY
    body = json.loads(sent.content)
    assert body["stream"] is True
    assert body["model"] == "claude-sonnet-5-5"
    assert body["max_tokens"] == 4096


async def test_untranslatable_request_sends_nothing() -> None:
    replay = Replay(STREAMS / "text.sse")

    _, error = await fails(replay, replace(REQUEST, response_format=JsonObjectFormat()))  # type: ignore[arg-type]

    assert error.category is ErrorCategory.BAD_REQUEST
    assert replay.requests == []


# --- recorded streams ----------------------------------------------------------------------


async def test_text() -> None:
    chunks = await stream(Replay(STREAMS / "text.sse"))

    assert text(chunks) == "Hello! How can I help?"
    assert chunks[0] == ChatChunk(content="Hello")  # the empty opener and pings: nothing
    assert chunks[-2] == ChatChunk(finish_reason=FinishReason.STOP)
    # input 4 + 15 cached (from message_start), output 8 (from message_delta)
    assert chunks[-1] == ChatChunk(usage=Usage(19, 8, cached_input_tokens=15))
    assert all(c.usage is None for c in chunks[:-1])


async def test_tool_use_blocks_become_tool_call_indexes() -> None:
    """Block 0 is text; blocks 1 and 2 are tools, which OpenAI's format numbers 0 and 1."""
    chunks = await stream(Replay(STREAMS / "tool_use.sse"))

    assert text(chunks) == "Let me check."
    deltas = [delta for chunk in chunks for delta in chunk.tool_calls]
    assert deltas == [
        ToolCallDelta(index=0, id="toolu_01Wx2Pq", name="get_weather", arguments=""),
        ToolCallDelta(index=0, arguments='{"ci'),
        ToolCallDelta(index=0, arguments='ty": "Paris"}'),
        ToolCallDelta(index=1, id="toolu_01Yz3Rs", name="get_time", arguments=""),
        ToolCallDelta(index=1, arguments='{"city": "Paris"}'),
    ]  # the empty partial_json fragment is dropped
    assert chunks[-2].finish_reason is FinishReason.TOOL_CALLS
    assert chunks[-1].usage == Usage(80, 41)


@pytest.mark.parametrize(
    ("fixture", "finish", "usage"),
    [
        ("max_tokens.sse", FinishReason.LENGTH, Usage(15, 5)),
        ("refusal.sse", FinishReason.CONTENT_FILTER, Usage(30, 0)),
        ("thinking.sse", FinishReason.STOP, Usage(20, 25)),
    ],
)
async def test_endings(fixture: str, finish: FinishReason, usage: Usage) -> None:
    chunks = await stream(Replay(STREAMS / fixture))

    assert chunks[-2].finish_reason is finish
    assert chunks[-1].usage == usage


async def test_thinking_is_not_relayed() -> None:
    chunks = await stream(Replay(STREAMS / "thinking.sse"))

    assert text(chunks) == "Paris."


async def test_error_event_mid_stream() -> None:
    received, error = await fails(Replay(STREAMS / "error_mid_stream.sse"))

    assert text(received) == "Once upon a"
    assert error.category is ErrorCategory.SERVER
    assert error.message == "Overloaded"
    assert error.provider == "anthropic"


async def test_truncated_stream() -> None:
    received, error = await fails(Replay(STREAMS / "truncated.sse"))

    assert text(received) == "Once upon a"
    assert error.category is ErrorCategory.MALFORMED
    assert "without message_stop" in error.message


async def test_http_error_before_the_stream() -> None:
    _, error = await fails(Replay(FIXTURES / "anthropic" / "errors" / "rate_limit_error.json"))

    assert error.category is ErrorCategory.RATE_LIMITED
    assert error.retry_after_s == 7
    assert error.upstream_request_id is not None


class DroppedConnection(httpx2.AsyncByteStream):
    """The first few events arrive, then the connection resets."""

    async def __aiter__(self) -> AsyncIterator[bytes]:
        body = (STREAMS / "text.sse").read_bytes()
        yield body[: body.index(b"Hello")]  # message_start, the opener, a ping...
        yield b'Hello"}}\n\n'  # ...and the first text_delta
        raise httpx2.ReadError("connection reset by peer")


async def test_connection_dropped_mid_stream() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, stream=DroppedConnection())

    received: list[ChatChunk] = []
    with pytest.raises(ProviderError) as exc_info:
        async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as client:
            async for chunk in AnthropicProvider(client, SETTINGS).stream(REQUEST, model="m"):
                received.append(chunk)

    assert received == [ChatChunk(content="Hello")]
    assert exc_info.value.category is ErrorCategory.CONNECTION
    assert exc_info.value.provider == "anthropic"


# --- the state machine, event by event -------------------------------------------------------


def event(data: dict[str, Any] | str) -> SSEEvent:
    return SSEEvent(data if isinstance(data, str) else json.dumps(data))


async def translate(*items: dict[str, Any] | str) -> list[ChatChunk]:
    async def events() -> AsyncIterator[SSEEvent]:
        for item in items:
            yield event(item)

    return [chunk async for chunk in stream_chunks(events(), provider="anthropic")]


START = {"type": "message_start", "message": {"usage": {"input_tokens": 3, "output_tokens": 1}}}
STOP = {"type": "message_stop"}


def delta(index: int, **body: Any) -> dict[str, Any]:
    return {"type": "content_block_delta", "index": index, "delta": body}


def finish(reason: str | None, **usage: int) -> dict[str, Any]:
    out: dict[str, Any] = {"type": "message_delta", "delta": {"stop_reason": reason}}
    if usage:
        out["usage"] = usage
    return out


async def test_without_a_final_count_the_start_usage_stands() -> None:
    chunks = await translate(START, finish("end_turn"), STOP)

    assert chunks == [ChatChunk(finish_reason=FinishReason.STOP), ChatChunk(usage=Usage(3, 1))]


async def test_text_in_the_block_start_and_unknown_events_are_handled() -> None:
    chunks = await translate(
        START,
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "text", "text": "Hi"},
        },
        {"type": "some_future_event", "detail": 1},
        delta(0, type="citations_delta", citation={}),
        delta(0, type="text_delta", text=""),
        finish("stop_sequence", output_tokens=2),
        STOP,
        {"type": "ping"},  # after message_stop: never read
    )

    assert chunks == [
        ChatChunk(content="Hi"),
        ChatChunk(finish_reason=FinishReason.STOP),
        ChatChunk(usage=Usage(3, 2)),
    ]


@pytest.mark.parametrize(
    ("error_type", "category"),
    [
        ("rate_limit_error", ErrorCategory.RATE_LIMITED),
        ("invalid_request_error", ErrorCategory.BAD_REQUEST),
        ("authentication_error", ErrorCategory.AUTH),
        ("a_new_error_type", ErrorCategory.SERVER),
    ],
)
async def test_error_event_types(error_type: str, category: ErrorCategory) -> None:
    with pytest.raises(ProviderError) as exc_info:
        await translate(START, {"type": "error", "error": {"type": error_type}})

    assert exc_info.value.category is category
    assert exc_info.value.message == "error event in stream"


@pytest.mark.parametrize(
    ("events", "detail"),
    [
        (["{not json"], "Unparseable message event"),
        ([{"type": "message_start", "message": "?"}], "Malformed message_start event"),
        (
            [
                START,
                {"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use"}},
            ],
            "Malformed tool_use block start",
        ),
        ([START, delta(0, type="text_delta")], "Malformed text_delta"),
        ([START, delta(0, type="input_json_delta", partial_json="{")], "which is no tool"),
        ([START, finish("pause_turn")], "Unknown stop_reason 'pause_turn'"),
        ([START, delta(0, type="text_delta", text="hi")], "ended without message_stop"),
        ([START, STOP], "ended without a stop_reason"),
    ],
    ids=[
        "not-json",
        "bad-start",
        "bad-block",
        "bad-delta",
        "orphan-tool-input",
        "unknown-stop",
        "no-stop",
        "stop-without-reason",
    ],
)
async def test_malformed_streams(events: list[dict[str, Any] | str], detail: str) -> None:
    with pytest.raises(ProviderError) as exc_info:
        await translate(*events)

    assert exc_info.value.category is ErrorCategory.MALFORMED
    assert detail in exc_info.value.message


# --- cleanup -------------------------------------------------------------------------------


async def test_closed_when_complete_and_when_abandoned() -> None:
    body = (STREAMS / "text.sse").read_bytes()
    complete, client = serving(body)
    async with client:
        [c async for c in AnthropicProvider(client, SETTINGS).stream(REQUEST, model="m")]
    assert complete.closed

    abandoned, client = serving(body)
    async with client:
        chunks = AnthropicProvider(client, SETTINGS).stream(REQUEST, model="m")
        await anext(chunks)
        await chunks.aclose()  # type: ignore[attr-defined]  # an async generator
    assert abandoned.closed
    assert abandoned.reads < len(abandoned.events)


# --- one client, both providers ------------------------------------------------------------

OPENAI = OpenAISettings(api_key=SecretStr("sk-openai-test"))
RECORDED = {
    ("openai", "text"): FIXTURES / "openai" / "streams" / "text.sse",
    ("anthropic", "text"): STREAMS / "text.sse",
    ("openai", "tools"): FIXTURES / "openai" / "streams" / "tool_calls.sse",
    ("anthropic", "tools"): STREAMS / "tool_use.sse",
}


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    routing = tmp_path / "routing.yaml"
    routing.write_text(
        "version: 1\naliases:\n"
        "  via-openai: { candidates: [{ provider: openai, model: gpt-4o-mini }] }\n"
        "  via-anthropic: { candidates: [{ provider: anthropic, model: claude-sonnet-5-5 }] }\n"
        "models:\n"
        "  openai: { gpt-4o-mini: { capabilities: [streaming, tools], context_window: 128000 } }\n"
        "  anthropic:\n"
        "    claude-sonnet-5-5: { capabilities: [streaming, tools], context_window: 200000 }\n",
        encoding="utf-8",
    )
    return Settings(
        _env_file=None, env="test", openai=OPENAI, anthropic=SETTINGS, routing_config=routing
    )


async def as_seen_by_the_sdk(
    app: FastAPI, client: httpx2.AsyncClient, provider: str, recording: str
) -> dict[str, Any]:
    """Stream one recording through the gateway and parse it the way any OpenAI client
    would: concatenate content, join tool-call fragments by index, keep the last finish
    reason and the usage."""
    upstream = Replay(RECORDED[provider, recording]).client()
    app.dependency_overrides[get_providers] = lambda: {
        "openai": OpenAIProvider(upstream, OPENAI),
        "anthropic": AnthropicProvider(upstream, SETTINGS),
    }
    sdk = openai.AsyncOpenAI(
        base_url="http://testserver/v1", api_key="gateway-key", http_client=client, max_retries=0
    )
    stream = await sdk.chat.completions.create(
        model=f"via-{provider}",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        stream_options={"include_usage": True},
    )
    seen: dict[str, Any] = {"content": "", "tools": {}, "finish": None, "usage": None, "roles": 0}
    async for chunk in stream:
        if chunk.usage is not None:
            seen["usage"] = (chunk.usage.prompt_tokens, chunk.usage.completion_tokens)
        for choice in chunk.choices:
            seen["roles"] += choice.delta.role == "assistant"
            seen["content"] += choice.delta.content or ""
            for call in choice.delta.tool_calls or []:
                tool = seen["tools"].setdefault(call.index, {"name": "", "arguments": ""})
                if call.function is not None:
                    tool["name"] += call.function.name or ""
                    tool["arguments"] += call.function.arguments or ""
            seen["finish"] = choice.finish_reason or seen["finish"]
    del app.dependency_overrides[get_providers]
    await upstream.aclose()
    return seen


async def test_the_same_client_parses_both_providers_identically(
    app: FastAPI, client: httpx2.AsyncClient
) -> None:
    openai_text = await as_seen_by_the_sdk(app, client, "openai", "text")
    anthropic_text = await as_seen_by_the_sdk(app, client, "anthropic", "text")

    assert (
        openai_text
        == anthropic_text
        == {
            "content": "Hello! How can I help?",
            "tools": {},
            "finish": "stop",
            "usage": (19, 8),
            "roles": 1,
        }
    )


async def test_tool_calls_parse_identically(app: FastAPI, client: httpx2.AsyncClient) -> None:
    openai_tools = await as_seen_by_the_sdk(app, client, "openai", "tools")
    anthropic_tools = await as_seen_by_the_sdk(app, client, "anthropic", "tools")

    expected_tools = {
        0: {"name": "get_weather", "arguments": '{"city": "Paris"}'},
        1: {"name": "get_time", "arguments": '{"city": "Paris"}'},
    }
    for seen in (openai_tools, anthropic_tools):
        assert seen["tools"] == expected_tools
        assert (seen["finish"], seen["usage"], seen["roles"]) == ("tool_calls", (80, 41), 1)
    # The one real difference: Claude said something before calling the tools.
    assert (openai_tools["content"], anthropic_tools["content"]) == ("", "Let me check.")
