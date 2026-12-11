"""A client that leaves *before* the first chunk: the wait for the provider is cancelled,
the upstream stream closed, and the request logged as 499 ``client_disconnected``.

(Leaving *after* the first chunk is the server's job to notice: it cancels the body, and
``sse_body`` cleans up; see ``test_usage_capture`` and the real-socket contract test.)
"""

import asyncio
import io
import json
import logging
from collections.abc import AsyncIterator, Iterator
from typing import Any

import pytest
from fastapi import FastAPI
from starlette.types import Message

from gateway.api.dependencies import get_providers
from gateway.api.streaming import ClientDisconnectedError, first_chunk
from gateway.core.context import RequestContext, request_context_var
from gateway.domain import ChatChunk, ErrorCategory, ProviderError
from tests.fakes import FakeProvider


class Client:
    """The ``receive`` side of an ASGI connection: what the server tells the app."""

    def __init__(self, *messages: Message) -> None:
        self.messages = list(messages)
        self.leave = asyncio.Event()
        self.listening = asyncio.Event()  # the app is waiting to hear of a disconnect
        self.waiting = 0  # receive() calls still blocked when the app stopped listening

    async def receive(self) -> Message:
        if self.messages:
            return self.messages.pop(0)
        self.waiting += 1
        self.listening.set()
        try:
            await self.leave.wait()
        finally:
            self.waiting -= 1
        return {"type": "http.disconnect"}


class Upstream:
    """A provider stream that sends ``chunks``, then stalls until cancelled."""

    def __init__(self, *chunks: ChatChunk | ProviderError) -> None:
        self.chunks = chunks
        self.closed = False
        self.reached_stall = asyncio.Event()

    async def stream(self) -> AsyncIterator[ChatChunk]:
        try:
            for item in self.chunks:
                if isinstance(item, ProviderError):
                    raise item
                yield item
            self.reached_stall.set()
            await asyncio.Event().wait()  # a slow first token, forever
            yield ChatChunk(content="never")  # pragma: no cover - never reached
        finally:
            self.closed = True


# --- first_chunk on its own -----------------------------------------------------------------


async def test_the_chunk_arrives_first() -> None:
    client, upstream = Client(), Upstream(ChatChunk(content="Hi"))

    assert await first_chunk(upstream.stream(), client.receive) == ChatChunk(content="Hi")
    assert client.waiting == 0  # stopped listening: the server's listener takes over
    assert not upstream.closed  # still needed for the rest of the stream


async def test_an_empty_stream() -> None:
    client = Client()

    async def empty() -> AsyncIterator[ChatChunk]:
        return
        yield  # pragma: no cover - makes this an async generator

    assert await first_chunk(empty(), client.receive) is None
    assert client.waiting == 0


async def test_a_provider_error_is_raised() -> None:
    client = Client()
    error = ProviderError(ErrorCategory.RATE_LIMITED, "slow down", provider="p")

    with pytest.raises(ProviderError) as exc_info:
        await first_chunk(Upstream(error).stream(), client.receive)

    assert exc_info.value is error
    assert client.waiting == 0


async def test_the_client_leaves_first() -> None:
    client, upstream = Client(), Upstream()
    context = RequestContext(request_id="r1")
    token = request_context_var.set(context)
    try:
        waiting = asyncio.create_task(first_chunk(upstream.stream(), client.receive))
        await upstream.reached_stall.wait()
        client.leave.set()
        with pytest.raises(ClientDisconnectedError):
            await waiting
    finally:
        request_context_var.reset(token)

    assert upstream.closed  # the upstream call was cancelled: no more tokens generated
    assert context.stream_outcome == "client_disconnected"
    assert context.usage is None  # nothing was relayed: nothing to account for


async def test_messages_before_the_disconnect_are_skipped() -> None:
    client, upstream = Client({"type": "http.request", "body": b"", "more_body": False}), Upstream()
    client.leave.set()

    with pytest.raises(ClientDisconnectedError):
        await first_chunk(upstream.stream(), client.receive)

    assert upstream.closed


async def test_a_plain_iterator_is_left_alone() -> None:
    """Only an async generator has ``aclose``; anything else is just dropped."""

    class Stalled:
        def __aiter__(self) -> "Stalled":
            return self

        async def __anext__(self) -> ChatChunk:
            await asyncio.Event().wait()
            raise StopAsyncIteration  # pragma: no cover - never reached

    client = Client()
    client.leave.set()

    with pytest.raises(ClientDisconnectedError):
        await first_chunk(Stalled(), client.receive)


async def test_cancelling_the_wait_cancels_both_sides() -> None:
    """If the request itself is cancelled (shutdown, a deadline), nothing is left running."""
    client, upstream = Client(), Upstream()
    waiting = asyncio.create_task(first_chunk(upstream.stream(), client.receive))
    await upstream.reached_stall.wait()

    waiting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiting

    assert upstream.closed
    assert client.waiting == 0


# --- through the app, at the ASGI level -------------------------------------------------------


@pytest.fixture
def slow(app: FastAPI) -> Iterator[FakeProvider]:
    provider = FakeProvider(name="mock", delay_s=30)  # a 30-second first token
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


@pytest.mark.usefixtures("client")  # runs the app's startup
async def test_leaving_during_a_slow_first_token(
    app: FastAPI, slow: FakeProvider, log_buffer: io.StringIO
) -> None:
    """ASGI by hand: in-process clients can't hang up before the response starts."""
    body = json.dumps(
        {"model": "fast", "messages": [{"role": "user", "content": "hi"}], "stream": True}
    ).encode()
    client = Client({"type": "http.request", "body": body, "more_body": False})
    sent: list[Message] = []

    async def send(message: Message) -> None:
        sent.append(message)

    scope: dict[str, Any] = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/chat/completions",
        "raw_path": b"/v1/chat/completions",
        "query_string": b"",
        "root_path": "",
        "headers": [(b"host", b"testserver"), (b"content-type", b"application/json")],
        "client": ("127.0.0.1", 50000),
        "server": ("testserver", 80),
        "state": {},
    }
    handling = asyncio.create_task(app(scope, client.receive, send))
    # The route has called the provider (now "thinking") and is watching the client.
    await client.listening.wait()
    assert slow.calls
    client.leave.set()
    async with asyncio.timeout(5):  # well before the 30-second first token
        await handling

    assert slow.closed == 1
    assert sent[0]["status"] == 499
    records = [json.loads(line) for line in log_buffer.getvalue().splitlines()]
    (access,) = [r for r in records if r["event"] == "request"]
    assert (access["status"], access["stream_outcome"]) == (499, "client_disconnected")
    assert access["level"] == "info"  # the client's choice, not our failure
    assert "input_tokens" not in access
