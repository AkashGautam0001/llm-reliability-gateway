"""Token usage recorded on the request context (and so in the access log) however the
response ends: the provider's own count when it arrives, an estimate, flagged, when not."""

import asyncio
import io
import json
import logging
from collections.abc import AsyncIterator, Iterator
from typing import Any

import httpx2
import pytest
from fastapi import FastAPI

from gateway.api.dependencies import get_providers
from gateway.api.streaming import sse_body
from gateway.core.context import RequestContext, request_context_var
from gateway.domain import (
    ChatChunk,
    ChatRequest,
    ErrorCategory,
    FinishReason,
    ImagePart,
    Message,
    ProviderError,
    Role,
    TextPart,
    ToolCall,
    ToolCallDelta,
    ToolSpec,
    Usage,
    UsageMeter,
    estimate_input_tokens,
)
from tests.fakes import FakeProvider

URL = "/v1/chat/completions"
HI = {"model": "fast", "messages": [{"role": "user", "content": "hi"}], "stream": True}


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


def logged_usage(buffer: io.StringIO) -> dict[str, Any]:
    records = [json.loads(line) for line in buffer.getvalue().splitlines()]
    (access,) = [r for r in records if r["event"] == "request"]
    keys = ("input_tokens", "output_tokens", "usage_estimated")
    return {key: access[key] for key in keys if key in access}


# --- through the route ---------------------------------------------------------------------


@pytest.mark.parametrize("include_usage", [True, False])
async def test_reported_usage_is_recorded(
    client: httpx2.AsyncClient, fake: FakeProvider, log_buffer: io.StringIO, include_usage: bool
) -> None:
    """Recorded even when the client didn't ask to see it: cost doesn't depend on that."""
    await client.post(URL, json={**HI, "stream_options": {"include_usage": include_usage}})

    assert logged_usage(log_buffer) == {
        "input_tokens": 5,
        "output_tokens": 4,
        "usage_estimated": False,
    }


async def test_missing_usage_is_estimated(
    client: httpx2.AsyncClient, fake: FakeProvider, log_buffer: io.StringIO
) -> None:
    fake.chunks = (
        ChatChunk(content="Hello"),
        ChatChunk(content=" from the fake."),
        ChatChunk(finish_reason=FinishReason.STOP),
    )  # a complete stream, but no usage chunk

    await client.post(URL, json=HI)

    assert logged_usage(log_buffer) == {
        "input_tokens": 1,  # "hi": 2 characters, rounded up
        "output_tokens": 5,  # "Hello from the fake.": 20 characters / 4
        "usage_estimated": True,
    }


async def test_usage_after_an_error_mid_stream_is_estimated(
    client: httpx2.AsyncClient, fake: FakeProvider, log_buffer: io.StringIO
) -> None:
    fake.chunks = (
        ChatChunk(content="Once upon"),
        ProviderError(ErrorCategory.SERVER, "overloaded", provider="mock"),
    )

    await client.post(URL, json=HI)

    assert logged_usage(log_buffer) == {
        "input_tokens": 1,
        "output_tokens": 3,  # what was relayed: a lower bound of what was generated
        "usage_estimated": True,
    }


async def test_an_empty_stream_used_no_output(
    client: httpx2.AsyncClient, fake: FakeProvider, log_buffer: io.StringIO
) -> None:
    fake.chunks = ()

    await client.post(URL, json=HI)

    assert logged_usage(log_buffer) == {
        "input_tokens": 1,
        "output_tokens": 0,
        "usage_estimated": True,
    }


async def test_failure_before_the_stream_records_no_usage(
    client: httpx2.AsyncClient, fake: FakeProvider, log_buffer: io.StringIO
) -> None:
    """No answer was produced, so there is nothing to account for."""
    fake.chunks = (ProviderError(ErrorCategory.RATE_LIMITED, "slow down", provider="mock"),)

    response = await client.post(URL, json=HI)

    assert response.status_code == 503  # upstream_rate_limited
    assert logged_usage(log_buffer) == {}


async def test_non_streamed_usage_is_recorded(
    client: httpx2.AsyncClient, fake: FakeProvider, log_buffer: io.StringIO
) -> None:
    await client.post(URL, json={**HI, "stream": False})

    assert logged_usage(log_buffer) == {
        "input_tokens": fake.result.usage.input_tokens,
        "output_tokens": fake.result.usage.output_tokens,
        "usage_estimated": False,
    }


# --- the generator's `finally`, on the exits the route can't easily show ---------------------


async def stalled(first: ChatChunk) -> AsyncIterator[ChatChunk]:
    """One chunk, then a provider that never sends another."""
    yield first
    await asyncio.Event().wait()


def body_in_context(chunks: AsyncIterator[ChatChunk]) -> tuple[RequestContext, Any]:
    context = RequestContext(request_id="r1")
    token = request_context_var.set(context)
    body = sse_body(
        None,
        chunks,
        id="c",
        created=1,
        model="m",
        include_usage=False,
        meter=UsageMeter(input_estimate=7),
    )
    request_context_var.reset(token)  # the body's own task copies the context when it runs
    return context, body


async def test_usage_is_recorded_when_the_client_disconnects() -> None:
    """The server cancels the body's task when the client leaves: ``finally`` still runs."""
    context, body = body_in_context(stalled(ChatChunk(content="12345678")))
    reader = asyncio.create_task(anext(body))
    token = request_context_var.set(context)
    try:
        await reader  # the first event
        waiting = asyncio.create_task(anext(body))
        await asyncio.sleep(0)  # now blocked on the stalled provider
        waiting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiting
    finally:
        request_context_var.reset(token)

    assert (context.usage, context.usage_estimated) == (Usage(7, 2), True)
    assert context.stream_outcome == "client_disconnected"


async def test_usage_is_recorded_when_the_body_is_closed_early() -> None:
    """Closing a suspended generator raises GeneratorExit at its ``yield``: ``finally`` runs."""
    context, body = body_in_context(stalled(ChatChunk(content="1234")))
    token = request_context_var.set(context)
    try:
        await anext(body)
        await body.aclose()
    finally:
        request_context_var.reset(token)

    assert (context.usage, context.usage_estimated) == (Usage(7, 1), True)


# --- the meter on its own -----------------------------------------------------------------


def test_meter_prefers_the_reported_usage() -> None:
    meter = UsageMeter(input_estimate=100)
    for chunk in (ChatChunk(content="x" * 400), ChatChunk(usage=Usage(3, 2))):
        meter.observe(chunk)

    assert meter.settle() == (Usage(3, 2), False)


def test_meter_counts_every_kind_of_output() -> None:
    meter = UsageMeter(input_estimate=10)
    meter.observe(ChatChunk(content="abcd"))  # 4
    meter.observe(ChatChunk(refusal="I can't."))  # 8
    meter.observe(
        ChatChunk(tool_calls=(ToolCallDelta(index=0, id="call_1", name="get_time", arguments=""),))
    )  # 8 (the id is not output)
    meter.observe(ChatChunk(tool_calls=(ToolCallDelta(index=0, arguments='{"tz":"UTC"}'),)))  # 11
    meter.observe(ChatChunk(finish_reason=FinishReason.TOOL_CALLS))

    assert meter.settle() == (Usage(10, 8), True)  # 31 characters, rounded up


def test_meter_for_a_request_estimates_its_prompt() -> None:
    request = ChatRequest(
        model="fast",
        messages=(
            Message(role=Role.SYSTEM, content=(TextPart("x" * 40),)),
            Message(role=Role.USER, content=(TextPart("y" * 20), ImagePart("https://e.x/a.png"))),
            Message(
                role=Role.ASSISTANT,
                content=(),
                tool_calls=(ToolCall(id="c1", name="look", arguments="{}"),),
            ),  # 6
        ),
        tools=(ToolSpec(name="look", description="Look up"),),  # 11
        max_tokens=500,  # reserved output is not input
    )

    meter = UsageMeter.for_request(request)

    assert meter.input_estimate == estimate_input_tokens(request) == 20 + 85  # 77 chars -> 20
