"""``stream=true`` through the route, with a scripted fake provider: what the client
receives in every situation, before and after the first byte."""

import io
import json
import logging
from collections.abc import Iterator
from typing import Any

import httpx2
import pytest
from fastapi import FastAPI

from gateway.api.dependencies import get_providers
from gateway.api.streaming import sse_body
from gateway.domain import (
    ChatChunk,
    ErrorCategory,
    FinishReason,
    ProviderError,
    ToolCallDelta,
    UsageMeter,
)
from tests.fakes import FakeProvider

URL = "/v1/chat/completions"


def chat(**extra: Any) -> dict[str, Any]:
    return {
        "model": "fast",
        "messages": [{"role": "user", "content": "hi"}],
        "stream": True,
        **extra,
    }


@pytest.fixture
def fake(app: FastAPI) -> Iterator[FakeProvider]:
    provider = FakeProvider(name="mock")
    app.dependency_overrides[get_providers] = lambda: {"mock": provider}
    yield provider
    app.dependency_overrides.clear()


@pytest.fixture
def log_buffer(app: FastAPI) -> io.StringIO:
    [handler] = logging.getLogger().handlers
    assert isinstance(handler, logging.StreamHandler)
    buffer = io.StringIO()
    handler.setStream(buffer)
    return buffer


def access_log(buffer: io.StringIO) -> dict[str, Any]:
    records = [json.loads(line) for line in buffer.getvalue().splitlines()]
    (access,) = [r for r in records if r["event"] == "request"]
    return access


def events(response: httpx2.Response) -> list[str]:
    """The `data` payloads, in order. Every event is exactly `data: ...` + blank line."""
    raw = response.text
    assert raw.endswith("\n\n")
    blocks = raw.removesuffix("\n\n").split("\n\n")
    assert all(block.startswith("data: ") and "\n" not in block for block in blocks)
    return [block.removeprefix("data: ") for block in blocks]


def chunks(response: httpx2.Response) -> list[dict[str, Any]]:
    payloads = events(response)
    assert payloads[-1] == "[DONE]"
    return [json.loads(p) for p in payloads[:-1]]


async def test_stream(client: httpx2.AsyncClient, fake: FakeProvider) -> None:
    response = await client.post(URL, json=chat())

    assert response.status_code == 200
    assert response.headers["content-type"] == "text/event-stream; charset=utf-8"
    assert response.headers["cache-control"] == "no-cache"
    assert response.headers["x-accel-buffering"] == "no"
    assert response.headers["x-gateway-provider"] == "mock"
    assert response.headers["x-gateway-model"] == "mock-small"
    body = chunks(response)
    assert [c["choices"][0]["delta"].get("content") for c in body] == [
        "Hello",
        " from the fake.",
        None,
    ]
    assert body[0]["choices"][0]["delta"]["role"] == "assistant"  # first chunk only
    assert body[1]["choices"][0]["delta"].get("role") is None
    assert body[-1]["choices"][0]["finish_reason"] == "stop"
    assert len({c["id"] for c in body}) == 1  # one completion id throughout
    assert body[0]["id"].startswith("chatcmpl-")
    assert all(c["object"] == "chat.completion.chunk" for c in body)
    assert all("usage" not in c for c in body)  # not asked for: not sent
    assert fake.closed == 1


async def test_usage_only_when_asked(client: httpx2.AsyncClient, fake: FakeProvider) -> None:
    response = await client.post(URL, json=chat(stream_options={"include_usage": True}))

    body = chunks(response)
    assert all(c["usage"] is None for c in body[:-1])  # like OpenAI: null until the end
    assert body[-1]["choices"] == []
    assert body[-1]["usage"] == {
        "prompt_tokens": 5,
        "completion_tokens": 4,
        "total_tokens": 9,
        "cost_usd": "0.0000021",  # the gateway's: mock-small's price
    }


async def test_tool_call_deltas_are_relayed(client: httpx2.AsyncClient, fake: FakeProvider) -> None:
    fake.chunks = (
        ChatChunk(tool_calls=(ToolCallDelta(index=0, id="call_1", name="weather", arguments=""),)),
        ChatChunk(tool_calls=(ToolCallDelta(index=0, arguments='{"city":"Paris"}'),)),
        ChatChunk(finish_reason=FinishReason.TOOL_CALLS),
    )

    body = chunks(await client.post(URL, json=chat()))

    start = body[0]["choices"][0]["delta"]["tool_calls"][0]
    assert (start["id"], start["type"], start["function"]["name"]) == (
        "call_1",
        "function",
        "weather",
    )
    assert (
        body[1]["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"]
        == '{"city":"Paris"}'
    )
    assert body[-1]["choices"][0]["finish_reason"] == "tool_calls"


async def test_failure_before_the_first_chunk_is_a_normal_error(
    client: httpx2.AsyncClient, fake: FakeProvider
) -> None:
    fake.chunks = (
        ProviderError(ErrorCategory.RATE_LIMITED, "slow down", provider="mock", retry_after_s=3),
    )

    response = await client.post(URL, json=chat())

    assert response.status_code == 503
    assert response.headers["content-type"] == "application/json"
    assert response.headers["retry-after"] == "3"
    assert response.json()["error"]["code"] == "upstream_rate_limited"


async def test_failure_mid_stream_is_an_error_event_without_done(
    client: httpx2.AsyncClient, fake: FakeProvider, log_buffer: io.StringIO
) -> None:
    fake.chunks = (
        ChatChunk(content="Once upon"),
        ProviderError(ErrorCategory.CONNECTION, "reset by peer", provider="mock"),
    )

    response = await client.post(URL, json=chat())

    assert response.status_code == 200  # already sent when the failure happened
    payloads = events(response)
    assert "[DONE]" not in payloads  # so no client mistakes this for a complete answer
    assert json.loads(payloads[0])["choices"][0]["delta"]["content"] == "Once upon"
    error = json.loads(payloads[-1])["error"]
    assert (error["code"], error["retryable"]) == ("upstream_error", True)
    assert error["request_id"] == response.headers["x-request-id"]
    assert "reset by peer" not in response.text  # provider details stay in the logs
    assert access_log(log_buffer)["stream_outcome"] == "upstream_error:upstream_error"
    assert fake.closed == 1


async def test_empty_stream(client: httpx2.AsyncClient, fake: FakeProvider) -> None:
    fake.chunks = ()

    response = await client.post(URL, json=chat())

    assert events(response) == ["[DONE]"]


async def test_outcome_is_logged(
    client: httpx2.AsyncClient, fake: FakeProvider, log_buffer: io.StringIO
) -> None:
    await client.post(URL, json=chat())

    access = access_log(log_buffer)
    assert access["stream_outcome"] == "completed"
    assert access["status"] == 200


async def test_non_streamed_requests_have_no_stream_outcome(
    client: httpx2.AsyncClient, fake: FakeProvider, log_buffer: io.StringIO
) -> None:
    await client.post(URL, json=chat(stream=False))

    assert "stream_outcome" not in access_log(log_buffer)


async def test_streaming_needs_a_streaming_model(app: FastAPI, client: httpx2.AsyncClient) -> None:
    """The route asks the router for streaming-capable candidates only."""
    calls: list[bool] = []
    router = app.state.config_manager.current.router
    real = router.candidates

    def spy(alias: str, request: Any, *, streaming: bool = False) -> Any:
        calls.append(streaming)
        return real(alias, request, streaming=streaming)

    router.candidates = spy
    fake = FakeProvider(name="mock")
    app.dependency_overrides[get_providers] = lambda: {"mock": fake}

    await client.post(URL, json=chat())
    await client.post(URL, json=chat(stream=False))

    assert calls == [True, False]


class PlainIterator:
    """An async iterator that is not a generator: it has no aclose() to call."""

    def __init__(self, *chunks: ChatChunk) -> None:
        self._chunks = iter(chunks)

    def __aiter__(self) -> "PlainIterator":
        return self

    async def __anext__(self) -> ChatChunk:
        try:
            return next(self._chunks)
        except StopIteration:
            raise StopAsyncIteration from None


async def test_sse_body_outside_a_request_and_with_a_plain_iterator() -> None:
    """Usable on its own: no request context to record the outcome in, and a provider
    stream that is any async iterator, not necessarily a generator."""
    body = sse_body(
        None,
        PlainIterator(ChatChunk(content="hi")),
        id="c",
        created=1,
        model="m",
        include_usage=False,
        meter=UsageMeter(input_estimate=1),
    )

    events = [event async for event in body]

    assert events[-1] == b"data: [DONE]\n\n"
    assert b'"content":"hi"' in events[0]
