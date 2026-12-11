"""OpenAIProvider.stream() against recorded OpenAI streams (``tests/fixtures/openai/streams``),
and proof that the upstream response is closed on every path.

The ``.sse`` fixtures are raw ``text/event-stream`` bodies in OpenAI's documented format,
including fields we don't model (``obfuscation``, ``service_tier``, token details).
"""

import json
from collections.abc import AsyncIterator
from pathlib import Path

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
    Message,
    ProviderError,
    Role,
    TextPart,
)
from gateway.providers.openai import OpenAIProvider
from gateway.settings import OpenAISettings, Settings
from tests.replay import FIXTURES, Replay

STREAMS = FIXTURES / "openai" / "streams"
KEY = "sk-test-0123456789abcdef"
SETTINGS = OpenAISettings(api_key=SecretStr(KEY))
REQUEST = ChatRequest(model="fast", messages=(Message(role=Role.USER, content=(TextPart("hi"),)),))


async def stream(replay: Replay) -> list[ChatChunk]:
    async with replay.client() as client:
        provider = OpenAIProvider(client, SETTINGS)
        return [chunk async for chunk in provider.stream(REQUEST, model="gpt-4o-mini")]


async def fails(replay: Replay) -> tuple[list[ChatChunk], ProviderError]:
    received: list[ChatChunk] = []
    with pytest.raises(ProviderError) as exc_info:
        async with replay.client() as client:
            async for chunk in OpenAIProvider(client, SETTINGS).stream(REQUEST, model="m"):
                received.append(chunk)
    return received, exc_info.value


def text(chunks: list[ChatChunk]) -> str:
    return "".join(c.content or "" for c in chunks)


# --- what is sent -------------------------------------------------------------------------


async def test_request() -> None:
    replay = Replay(STREAMS / "text.sse")

    await stream(replay)

    (sent,) = replay.requests
    assert str(sent.url) == "https://api.openai.com/v1/chat/completions"
    assert sent.headers["authorization"] == f"Bearer {KEY}"
    body = json.loads(sent.content)
    assert body["stream"] is True
    assert body["stream_options"] == {"include_usage": True}  # always: cost needs it
    assert body["model"] == "gpt-4o-mini"


# --- recorded streams, normalised ---------------------------------------------------------


async def test_text() -> None:
    chunks = await stream(Replay(STREAMS / "text.sse"))

    assert text(chunks) == "Hello! How can I help?"
    # The role-only opener (content "") carries nothing and is dropped.
    assert chunks[0] == ChatChunk(content="Hello")
    assert chunks[-2] == ChatChunk(finish_reason=FinishReason.STOP)
    usage = chunks[-1].usage
    assert usage is not None
    assert (usage.input_tokens, usage.output_tokens) == (19, 8)
    assert all(c.usage is None for c in chunks[:-1])


async def test_parallel_tool_calls_in_fragments() -> None:
    chunks = await stream(Replay(STREAMS / "tool_calls.sse"))

    calls: dict[int, dict[str, str]] = {}
    for chunk in chunks:
        for delta in chunk.tool_calls:
            call = calls.setdefault(delta.index, {"id": "", "name": "", "arguments": ""})
            call["id"] += delta.id or ""
            call["name"] += delta.name or ""
            call["arguments"] += delta.arguments or ""

    assert calls == {
        0: {"id": "call_Bo7S3Yf2kV", "name": "get_weather", "arguments": '{"city": "Paris"}'},
        1: {"id": "call_Xq81pRtLm0", "name": "get_time", "arguments": '{"city": "Paris"}'},
    }
    assert text(chunks) == ""  # content: null throughout
    assert chunks[-2].finish_reason is FinishReason.TOOL_CALLS
    assert chunks[-1].usage is not None


async def test_refusal() -> None:
    chunks = await stream(Replay(STREAMS / "refusal.sse"))

    assert "".join(c.refusal or "" for c in chunks) == "I'm sorry, I can't help with that."
    assert all(c.refusal != "" for c in chunks)  # the empty opener is dropped
    assert text(chunks) == ""


async def test_length() -> None:
    chunks = await stream(Replay(STREAMS / "length.sse"))

    assert text(chunks) == "Recursion is when"
    assert chunks[-2].finish_reason is FinishReason.LENGTH


async def test_error_event_mid_stream() -> None:
    received, error = await fails(Replay(STREAMS / "error_mid_stream.sse"))

    assert text(received) == "Once upon a"
    assert error.category is ErrorCategory.SERVER
    assert error.message.startswith("The server had an error")
    assert error.provider == "openai"


async def test_truncated_stream() -> None:
    received, error = await fails(Replay(STREAMS / "truncated.sse"))

    assert text(received) == "Once upon a"
    assert error.category is ErrorCategory.MALFORMED


async def test_http_error_before_the_stream() -> None:
    _, error = await fails(Replay(FIXTURES / "openai" / "errors" / "rate_limit_exceeded.json"))

    assert error.category is ErrorCategory.RATE_LIMITED
    assert error.retry_after_s == 1.25
    assert error.upstream_request_id is not None


# --- the upstream response is always closed ------------------------------------------------


class TrackedStream(httpx2.AsyncByteStream):
    """A response body that delivers one SSE event per read and records whether it was
    closed, which is what returns the connection to the pool (or closes it)."""

    def __init__(self, body: bytes) -> None:
        self.events = [event + b"\n\n" for event in body.split(b"\n\n") if event]
        self.reads = 0
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for event in self.events:
            self.reads += 1
            yield event

    async def aclose(self) -> None:
        self.closed = True


def serving(body: bytes, status: int = 200) -> tuple[TrackedStream, httpx2.AsyncClient]:
    tracked = TrackedStream(body)

    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            status, stream=tracked, headers={"content-type": "text/event-stream"}
        )

    return tracked, httpx2.AsyncClient(transport=httpx2.MockTransport(handler))


def provider(client: httpx2.AsyncClient) -> OpenAIProvider:
    return OpenAIProvider(client, SETTINGS)


async def read_all(chunks: AsyncIterator[ChatChunk]) -> None:
    async for _ in chunks:
        pass


@pytest.mark.parametrize(
    ("fixture", "status", "raises"),
    [
        ("text.sse", 200, False),
        ("error_mid_stream.sse", 200, True),
        ("truncated.sse", 200, True),
        ("text.sse", 500, True),  # an error status: the body is read for its message
    ],
    ids=["complete", "error-event", "truncated", "error-status"],
)
async def test_closed_after_every_ending(fixture: str, status: int, raises: bool) -> None:
    tracked, client = serving((STREAMS / fixture).read_bytes(), status)

    async with client:
        if raises:
            with pytest.raises(ProviderError):
                await read_all(provider(client).stream(REQUEST, model="m"))
        else:
            await read_all(provider(client).stream(REQUEST, model="m"))

    assert tracked.closed


async def test_closed_when_a_chunk_is_garbage() -> None:
    tracked, client = serving(b"data: {not json\n\ndata: [DONE]\n\n")

    async with client:
        with pytest.raises(ProviderError) as exc_info:
            await read_all(provider(client).stream(REQUEST, model="m"))

    assert exc_info.value.category is ErrorCategory.MALFORMED
    assert tracked.closed


async def test_closed_and_not_read_further_when_the_caller_walks_away() -> None:
    tracked, client = serving((STREAMS / "text.sse").read_bytes())

    async with client:
        chunks = provider(client).stream(REQUEST, model="m")
        assert await anext(chunks) == ChatChunk(content="Hello")
        await chunks.aclose()  # type: ignore[attr-defined]  # an async generator

    assert tracked.closed
    assert tracked.reads < len(tracked.events)  # the rest was never pulled (backpressure)


async def test_stops_at_done() -> None:
    """Nothing after [DONE] is read, and the response is closed right away."""
    body = (STREAMS / "length.sse").read_bytes() + b"data: never read\n\n"
    tracked, client = serving(body)

    async with client:
        chunks = [c async for c in provider(client).stream(REQUEST, model="m")]

    assert chunks[-1].usage is not None
    assert tracked.reads == len(tracked.events) - 1
    assert tracked.closed


# --- through the gateway, with the OpenAI SDK ----------------------------------------------


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    routing = tmp_path / "routing.yaml"
    routing.write_text(
        "version: 1\naliases:\n  fast:\n    candidates:\n"
        "      - { provider: openai, model: gpt-4o-mini }\n"
        "models:\n  openai:\n"
        "    gpt-4o-mini: { capabilities: [streaming, tools], context_window: 128000 }\n",
        encoding="utf-8",
    )
    return Settings(_env_file=None, env="test", openai=SETTINGS, routing_config=routing)


@pytest.mark.parametrize("fixture", ["text.sse", "tool_calls.sse"])
async def test_sdk_through_the_gateway_to_a_recorded_stream(
    app: FastAPI, client: httpx2.AsyncClient, fixture: str
) -> None:
    replay = Replay(STREAMS / fixture)
    upstream = replay.client()
    app.dependency_overrides[get_providers] = lambda: {"openai": OpenAIProvider(upstream, SETTINGS)}
    sdk = openai.AsyncOpenAI(
        base_url="http://testserver/v1", api_key="gateway-key", http_client=client, max_retries=0
    )

    stream = await sdk.chat.completions.create(
        model="fast",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        stream_options={"include_usage": True},
    )
    content, arguments, finish, usage = "", {}, None, None
    async for chunk in stream:
        if chunk.usage is not None:
            usage = chunk.usage
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta
        content += delta.content or ""
        for call in delta.tool_calls or []:
            arguments[call.index] = arguments.get(call.index, "") + (
                call.function.arguments or "" if call.function else ""
            )
        finish = chunk.choices[0].finish_reason or finish
    app.dependency_overrides.clear()
    await upstream.aclose()

    if fixture == "text.sse":
        assert (content, finish) == ("Hello! How can I help?", "stop")
    else:
        assert finish == "tool_calls"
        assert [json.loads(a) for a in arguments.values()] == [{"city": "Paris"}] * 2
    assert usage is not None
    assert usage.total_tokens > 0
