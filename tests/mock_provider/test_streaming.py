import json
from collections.abc import AsyncIterator
from typing import Any

import httpx2
import openai
import pytest
from fastapi import FastAPI

from mock_provider.app import create_app
from mock_provider.sse import encode_event

FIXED_TIME = 1_765_000_000


@pytest.fixture
def mock_app() -> FastAPI:
    return create_app(clock=lambda: FIXED_TIME)


@pytest.fixture
async def mock_client(mock_app: FastAPI) -> AsyncIterator[httpx2.AsyncClient]:
    transport = httpx2.ASGITransport(app=mock_app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://mock") as client:
        yield client


def body(text: str = "stream this please", **extra: Any) -> dict[str, Any]:
    return {
        "model": "mock-small",
        "messages": [{"role": "user", "content": text}],
        "stream": True,
        **extra,
    }


async def read_events(
    client: httpx2.AsyncClient, payload: dict[str, Any]
) -> tuple[httpx2.Response, list[str]]:
    """Parse the SSE wire format by hand: 'data: ...' lines, events split by blank lines."""
    events: list[str] = []
    async with client.stream("POST", "/v1/chat/completions", json=payload) as response:
        async for line in response.aiter_lines():
            if line.startswith("data: "):
                events.append(line.removeprefix("data: "))
            else:
                assert line == "", f"unexpected SSE line: {line!r}"
    return response, events


async def test_stream_reassembles_into_the_full_reply(mock_client: httpx2.AsyncClient) -> None:
    response, events = await read_events(mock_client, body())

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert events[-1] == "[DONE]"

    chunks = [json.loads(event) for event in events[:-1]]
    text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
    assert text == "Mock reply to: stream this please"


async def test_stream_matches_the_non_streamed_reply(mock_client: httpx2.AsyncClient) -> None:
    plain = (await mock_client.post("/v1/chat/completions", json=body(stream=False))).json()
    _, events = await read_events(mock_client, body(stream_options={"include_usage": True}))

    chunks = [json.loads(event) for event in events[:-1]]
    text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"])
    assert text == plain["choices"][0]["message"]["content"]
    assert chunks[-1]["usage"] == plain["usage"]
    assert len({c["id"] for c in chunks}) == 1  # every chunk of one stream shares its id


async def test_chunk_sequence_follows_openai(mock_client: httpx2.AsyncClient) -> None:
    _, events = await read_events(mock_client, body("hi"))

    chunks = [json.loads(event) for event in events[:-1]]
    deltas = [c["choices"][0]["delta"] for c in chunks]
    finish = [c["choices"][0]["finish_reason"] for c in chunks]
    assert deltas == [
        {"role": "assistant", "content": ""},
        {"content": "Mock"},
        {"content": " reply"},
        {"content": " to:"},
        {"content": " hi"},
        {},
    ]
    assert finish == [None, None, None, None, None, "stop"]
    assert all(c["object"] == "chat.completion.chunk" for c in chunks)
    assert all(c["created"] == FIXED_TIME for c in chunks)
    assert all("usage" not in c for c in chunks)


async def test_usage_chunk_only_when_requested(mock_client: httpx2.AsyncClient) -> None:
    _, events = await read_events(mock_client, body("hi", stream_options={"include_usage": True}))

    chunks = [json.loads(event) for event in events[:-1]]
    *content_chunks, usage_chunk = chunks
    assert all(c["usage"] is None for c in content_chunks)
    assert usage_chunk["choices"] == []
    assert usage_chunk["usage"] == {"prompt_tokens": 1, "completion_tokens": 4, "total_tokens": 5}


async def test_max_tokens_in_a_stream(mock_client: httpx2.AsyncClient) -> None:
    _, events = await read_events(mock_client, body("one two three", max_tokens=2))

    chunks = [json.loads(event) for event in events[:-1]]
    text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
    assert text == "Mock reply"
    assert chunks[-1]["choices"][0]["finish_reason"] == "length"


async def test_openai_sdk_streams_from_the_mock(mock_client: httpx2.AsyncClient) -> None:
    sdk = openai.AsyncOpenAI(
        base_url="http://mock/v1", api_key="test-key", http_client=mock_client, max_retries=0
    )

    stream = await sdk.chat.completions.create(
        model="mock-small",
        messages=[{"role": "user", "content": "count to three"}],
        stream=True,
        stream_options={"include_usage": True},
    )
    pieces: list[str] = []
    usage = None
    finish_reason = None
    async for chunk in stream:
        if chunk.choices:
            pieces.append(chunk.choices[0].delta.content or "")
            finish_reason = chunk.choices[0].finish_reason or finish_reason
        if chunk.usage is not None:
            usage = chunk.usage

    assert "".join(pieces) == "Mock reply to: count to three"
    assert finish_reason == "stop"
    assert usage is not None
    assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) == (3, 6, 9)


def test_encode_event() -> None:
    assert encode_event('{"a": 1}') == b'data: {"a": 1}\n\n'
    assert encode_event("[DONE]") == b"data: [DONE]\n\n"
