"""Streaming from an OpenAI-compatible upstream: the SSE parser, chunk parsing, and
``MockProvider.stream()`` against the real mock on a socket (and ``MockTransport`` for
what the mock can't produce)."""

import asyncio
import json
import time
from collections.abc import AsyncIterator, Callable, Iterator
from typing import Any

import httpx2
import pytest
from pydantic import AnyHttpUrl

from gateway.domain import (
    ChatChunk,
    ChatRequest,
    ErrorCategory,
    FinishReason,
    Message,
    ProviderError,
    Role,
    TextPart,
    ToolCallDelta,
    Usage,
)
from gateway.providers.mock import MockProvider
from gateway.providers.openai_compat import chat_body, parse_chunk
from gateway.providers.sse import SSEEvent, iter_sse_events
from gateway.settings import MockProviderSettings

REQUEST = ChatRequest(
    model="fast", messages=(Message(role=Role.USER, content=(TextPart("tell me a story"),)),)
)


async def lines(*items: str) -> AsyncIterator[str]:
    for item in items:
        yield item


async def events(*items: str) -> list[SSEEvent]:
    return [event async for event in iter_sse_events(lines(*items))]


# --- the SSE parser ---------------------------------------------------------------------------


async def test_data_events() -> None:
    assert await events("data: one", "", "data: two", "") == [SSEEvent("one"), SSEEvent("two")]


async def test_event_names_multi_line_data_and_comments() -> None:
    parsed = await events(
        ": keep-alive",
        "event: message_start",
        "data: {",
        'data: "a": 1}',
        "id: 7",
        "",
        "",  # blank lines without data dispatch nothing
        "data:no-space",
        "",
    )

    assert parsed == [
        SSEEvent('{\n"a": 1}', event="message_start"),
        SSEEvent("no-space"),  # the space after the colon is optional
    ]


async def test_an_unterminated_last_event_is_discarded() -> None:
    """The stream ended mid-event (no blank line yet): half an event is not an event."""
    assert await events("data: complete", "", 'data: {"cut in ha') == [SSEEvent("complete")]


# --- chunks ----------------------------------------------------------------------------------


def wire_chunk(delta: dict[str, Any] | None = None, **extra: Any) -> str:
    chunk: dict[str, Any] = {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "m",
        "choices": [] if delta is None else [{"index": 0, "delta": delta, "finish_reason": None}],
    }
    for key, value in extra.items():
        if key == "finish_reason":
            chunk["choices"][0]["finish_reason"] = value
        else:
            chunk[key] = value
    return json.dumps(chunk)


@pytest.mark.parametrize(
    ("data", "expected"),
    [
        (wire_chunk({"role": "assistant", "content": ""}), None),
        (wire_chunk({"content": "Hel"}), ChatChunk(content="Hel")),
        (wire_chunk({}, finish_reason="stop"), ChatChunk(finish_reason=FinishReason.STOP)),
        (
            wire_chunk(
                {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "weather", "arguments": ""},
                        }
                    ]
                }
            ),
            ChatChunk(
                tool_calls=(ToolCallDelta(index=0, id="call_1", name="weather", arguments=""),)
            ),
        ),
        (
            wire_chunk({"tool_calls": [{"index": 0, "function": {"arguments": '{"ci'}}]}),
            ChatChunk(tool_calls=(ToolCallDelta(index=0, arguments='{"ci'),)),
        ),
        (
            wire_chunk({"tool_calls": [{"index": 1}]}),
            ChatChunk(tool_calls=(ToolCallDelta(index=1),)),
        ),
        (wire_chunk({"refusal": "No."}), ChatChunk(refusal="No.")),
        (
            wire_chunk(usage={"prompt_tokens": 3, "completion_tokens": 5, "total_tokens": 8}),
            ChatChunk(usage=Usage(3, 5)),
        ),
        (wire_chunk(), None),  # no choices, no usage
    ],
    ids=[
        "role-only",
        "content",
        "finish",
        "tool-start",
        "tool-args",
        "tool-bare",
        "refusal",
        "usage",
        "empty",
    ],
)
def test_parse_chunk(data: str, expected: ChatChunk | None) -> None:
    assert parse_chunk(data, provider="mock") == expected


@pytest.mark.parametrize(
    ("data", "category", "detail"),
    [
        (
            '{"error": {"message": "overloaded", "type": "server_error"}}',
            ErrorCategory.SERVER,
            "overloaded",
        ),
        ('{"error": {}}', ErrorCategory.SERVER, "error event in stream"),
        ("not json", ErrorCategory.MALFORMED, "Unparseable stream chunk"),
        (
            wire_chunk({}, finish_reason="exploded"),
            ErrorCategory.MALFORMED,
            "Unparseable stream chunk",
        ),
    ],
    ids=["error-event", "bare-error-event", "not-json", "unknown-finish-reason"],
)
def test_bad_chunks(data: str, category: ErrorCategory, detail: str) -> None:
    with pytest.raises(ProviderError) as exc_info:
        parse_chunk(data, provider="mock")

    assert exc_info.value.category is category
    assert detail in exc_info.value.message


def test_stream_body_always_asks_for_usage() -> None:
    body = chat_body(REQUEST, model="m", stream=True)

    assert body["stream"] is True
    assert body["stream_options"] == {"include_usage": True}


# --- against the real mock, on a socket -----------------------------------------------------


@pytest.fixture
def mock_admin(live_url: str) -> Iterator[Callable[..., None]]:
    """Set the live mock's faults; reset faults and stream stats around each test."""
    with httpx2.Client(base_url=live_url) as admin:
        admin.delete("/_mock/faults")
        admin.delete("/_mock/stats")

        def set_faults(**config: Any) -> None:
            admin.put("/_mock/faults", json=config).raise_for_status()

        yield set_faults
        admin.delete("/_mock/faults")


def stats(live_url: str) -> dict[str, int]:
    response = httpx2.get(f"{live_url}/_mock/stats")
    data: dict[str, int] = response.json()
    return data


def live_provider(client: httpx2.AsyncClient, live_url: str, timeout_s: float) -> MockProvider:
    settings = MockProviderSettings(base_url=AnyHttpUrl(f"{live_url}/v1"), timeout_s=timeout_s)
    return MockProvider(client, settings)


@pytest.fixture
async def provider(live_url: str) -> AsyncIterator[MockProvider]:
    async with httpx2.AsyncClient() as client:
        yield live_provider(client, live_url, timeout_s=5)


async def collect(provider: MockProvider) -> list[ChatChunk]:
    return [chunk async for chunk in provider.stream(REQUEST, model="mock-small")]


async def test_streams_the_reply(provider: MockProvider, mock_admin: Callable[..., None]) -> None:
    chunks = await collect(provider)

    text = "".join(c.content or "" for c in chunks)
    assert text.startswith("Mock reply to: tell me a story")
    assert len([c for c in chunks if c.content]) > 1  # really in pieces
    assert chunks[-2].finish_reason is FinishReason.STOP
    assert chunks[-1].usage is not None  # requested even though the client didn't ask
    assert chunks[-1].usage.output_tokens > 0


async def test_error_before_the_stream(
    provider: MockProvider, mock_admin: Callable[..., None]
) -> None:
    mock_admin(error_rate=1.0, error_status=429, retry_after_s=2)

    with pytest.raises(ProviderError) as exc_info:
        await collect(provider)

    assert exc_info.value.category is ErrorCategory.RATE_LIMITED
    assert exc_info.value.retry_after_s == 2


async def test_connection_cut_mid_stream(
    provider: MockProvider, mock_admin: Callable[..., None]
) -> None:
    mock_admin(cut_after_chunks=3)
    received = []

    with pytest.raises(ProviderError) as exc_info:
        async for chunk in provider.stream(REQUEST, model="mock-small"):
            received.append(chunk)

    assert exc_info.value.category is ErrorCategory.CONNECTION
    assert received  # the first chunks did arrive


async def test_silence_between_chunks_times_out(
    live_url: str, mock_admin: Callable[..., None]
) -> None:
    mock_admin(chunk_delay_ms=2000)  # longer than the 0.5 s read timeout

    async with httpx2.AsyncClient() as client:
        with pytest.raises(ProviderError) as exc_info:
            await collect(live_provider(client, live_url, timeout_s=0.5))

    assert exc_info.value.category is ErrorCategory.TIMEOUT


async def test_closing_early_closes_the_upstream(
    provider: MockProvider, mock_admin: Callable[..., None], live_url: str
) -> None:
    """A caller that stops reading must not leave the upstream streaming into the void."""
    mock_admin(chunk_delay_ms=200)
    chunks = provider.stream(REQUEST, model="mock-small")

    assert await anext(chunks)
    await chunks.aclose()  # type: ignore[attr-defined]  # an async generator

    deadline = time.monotonic() + 5
    while stats(live_url)["cancelled"] != 1:
        assert time.monotonic() < deadline, stats(live_url)
        await asyncio.sleep(0.05)
    assert stats(live_url)["completed"] == 0


# --- what the mock can't produce -----------------------------------------------------------


def transport(body: bytes) -> httpx2.AsyncClient:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, content=body, headers={"content-type": "text/event-stream"})

    return httpx2.AsyncClient(transport=httpx2.MockTransport(handler))


def mock_provider(client: httpx2.AsyncClient) -> MockProvider:
    return MockProvider(client, MockProviderSettings(base_url=AnyHttpUrl("http://mock/v1")))


async def test_a_stream_without_done_is_not_trusted() -> None:
    body = f"data: {wire_chunk({'content': 'half an ans'})}\n\n".encode()
    async with transport(body) as client:
        stream = mock_provider(client).stream(REQUEST, model="m")

        assert await anext(stream) == ChatChunk(content="half an ans")
        with pytest.raises(ProviderError, match="without \\[DONE\\]") as exc_info:
            await anext(stream)

    assert exc_info.value.category is ErrorCategory.MALFORMED


async def test_anything_after_done_is_ignored() -> None:
    body = (
        f"data: {wire_chunk({'content': 'hi'}, finish_reason='stop')}\n\ndata: [DONE]\n\n"
        "data: this would be malformed\n\n"
    ).encode()
    async with transport(body) as client:
        chunks = [c async for c in mock_provider(client).stream(REQUEST, model="m")]

    assert chunks == [ChatChunk(content="hi", finish_reason=FinishReason.STOP)]


async def test_done_without_a_finish_reason_is_malformed() -> None:
    """[DONE] says the stream is over, but without a finish reason nothing says the
    answer is: passing on [DONE] would vouch for an answer that may be cut short."""
    body = f"data: {wire_chunk({'content': 'hi'})}\n\ndata: [DONE]\n\n".encode()
    async with transport(body) as client:
        received = []
        with pytest.raises(ProviderError) as exc_info:
            async for chunk in mock_provider(client).stream(REQUEST, model="m"):
                received.append(chunk)

    assert received == [ChatChunk(content="hi")]
    assert exc_info.value.category is ErrorCategory.MALFORMED
    assert exc_info.value.message == "The stream ended without a finish reason."


async def test_error_event_mid_stream() -> None:
    body = (
        f"data: {wire_chunk({'content': 'hi'})}\n\n"
        'data: {"error": {"message": "The server had an error", "type": "server_error"}}\n\n'
    ).encode()
    async with transport(body) as client:
        with pytest.raises(ProviderError) as exc_info:
            [c async for c in mock_provider(client).stream(REQUEST, model="m")]

    assert exc_info.value.category is ErrorCategory.SERVER
    assert exc_info.value.message == "The server had an error"
