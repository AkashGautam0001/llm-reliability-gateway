"""Stream conformance: every adapter, every recorded stream, both layers.

For each source (the mock provider on a real socket, and every recorded OpenAI and
Anthropic stream):

* the adapter's ``ChatChunk``s follow ``check_chunks`` (the shape the gateway relies on);
* the gateway's SSE body follows ``check_stream`` (OpenAI's chunk contract), with and
  without ``include_usage``;
* and both layers tell the same story: the gateway adds nothing and loses nothing.

The rules themselves live in ``tests/conformance.py`` and are tested in
``tests/unit/test_conformance_checks.py``.
"""

from collections.abc import AsyncIterator, Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx2
import pytest
from fastapi import FastAPI
from pydantic import AnyHttpUrl, SecretStr

from gateway.api.dependencies import get_providers
from gateway.domain import (
    ChatChunk,
    ChatRequest,
    FinishReason,
    Message,
    Role,
    TextPart,
    ToolCallDelta,
    Usage,
)
from gateway.providers import CallTimeouts
from gateway.providers.anthropic import AnthropicProvider
from gateway.providers.base import Provider
from gateway.providers.mock import MockProvider
from gateway.providers.openai import OpenAIProvider
from gateway.settings import AnthropicSettings, MockProviderSettings, OpenAISettings, Settings
from tests.conformance import Answer, check_chunks, check_stream, collect, stream_body
from tests.replay import FIXTURES, Replay

OPENAI = OpenAISettings(api_key=SecretStr("sk-openai-test"))
ANTHROPIC = AnthropicSettings(api_key=SecretStr("sk-ant-test-0123456789abcdef"))
REQUEST = ChatRequest(model="any", messages=(Message(role=Role.USER, content=(TextPart("hi"),)),))

# Recordings that end in a failure: an error event, or a cut-off stream.
FAILING = {"error_mid_stream", "truncated"}
RECORDINGS = sorted(
    (path.parent.parent.name, path.stem)
    for provider in ("openai", "anthropic")
    for path in (FIXTURES / provider / "streams").glob("*.sse")
)


def recording(provider: str, name: str) -> Path:
    return FIXTURES / provider / "streams" / f"{name}.sse"


def adapter(provider: str, client: httpx2.AsyncClient) -> Provider:
    if provider == "openai":
        return OpenAIProvider(client, OPENAI)
    return AnthropicProvider(client, ANTHROPIC)


@pytest.fixture
def settings(tmp_path: Path, live_url: str) -> Settings:
    routing = tmp_path / "routing.yaml"
    routing.write_text(
        "version: 1\naliases:\n"
        "  mock: { candidates: [{ provider: mock, model: mock-small }] }\n"
        "  openai: { candidates: [{ provider: openai, model: gpt-4o-mini }] }\n"
        "  anthropic: { candidates: [{ provider: anthropic, model: claude-sonnet-5-5 }] }\n"
        "models:\n"
        "  mock: { mock-small: { capabilities: [streaming], context_window: 16000 } }\n"
        "  openai: { gpt-4o-mini: { capabilities: [streaming], context_window: 128000 } }\n"
        "  anthropic:\n"
        "    claude-sonnet-5-5: { capabilities: [streaming], context_window: 200000 }\n",
        encoding="utf-8",
    )
    return Settings(
        _env_file=None,
        env="test",
        mock=MockProviderSettings(base_url=AnyHttpUrl(f"{live_url}/v1")),
        openai=OPENAI,
        anthropic=ANTHROPIC,
        routing_config=routing,
    )


@pytest.fixture
def mock_admin(live_url: str) -> Iterator[httpx2.Client]:
    with httpx2.Client(base_url=live_url) as admin:
        admin.delete("/_mock/faults")
        yield admin


def body(alias: str, *, include_usage: bool, **extra: Any) -> dict[str, Any]:
    return {
        "model": alias,
        "messages": [{"role": "user", "content": "hi"}],
        "stream": True,
        "stream_options": {"include_usage": include_usage},
        **extra,
    }


def same_story(adapter_said: Answer, gateway_said: Answer, *, include_usage: bool) -> None:
    """The gateway relays exactly what the adapter yielded."""
    assert gateway_said.content == adapter_said.content
    assert gateway_said.refusal == adapter_said.refusal
    assert gateway_said.tool_calls == adapter_said.tool_calls
    assert gateway_said.finish_reason == adapter_said.finish_reason
    assert gateway_said.usage == (adapter_said.usage if include_usage else None)


# --- recorded provider streams ----------------------------------------------------------------


@pytest.mark.parametrize(("provider", "name"), RECORDINGS, ids=[f"{p}-{n}" for p, n in RECORDINGS])
@pytest.mark.parametrize("include_usage", [True, False], ids=["usage", "no-usage"])
async def test_recorded_streams_conform(
    app: FastAPI, client: httpx2.AsyncClient, provider: str, name: str, include_usage: bool
) -> None:
    complete = name not in FAILING

    # The adapter layer.
    async with Replay(recording(provider, name)).client() as upstream:
        chunks, error = await collect(adapter(provider, upstream).stream(REQUEST, model="m"))
    assert (error is None) == complete
    adapter_said = check_chunks(chunks, complete=complete)

    # The wire, through the gateway.
    async with Replay(recording(provider, name)).client() as upstream:
        app.dependency_overrides[get_providers] = lambda: {provider: adapter(provider, upstream)}
        raw = await stream_body(client, body(provider, include_usage=include_usage))
    gateway_said = check_stream(raw, include_usage=include_usage)

    assert (gateway_said.error is None) == complete
    same_story(adapter_said, gateway_said, include_usage=include_usage)
    if complete:
        assert adapter_said.usage is not None  # both providers report it


# --- the mock provider, on a real socket -------------------------------------------------------


@pytest.mark.parametrize(
    ("extra", "finish"), [({}, "stop"), ({"max_tokens": 2}, "length")], ids=["stop", "length"]
)
@pytest.mark.parametrize("include_usage", [True, False], ids=["usage", "no-usage"])
async def test_mock_streams_conform(
    client: httpx2.AsyncClient,
    live_url: str,
    mock_admin: httpx2.Client,
    extra: dict[str, Any],
    finish: str,
    include_usage: bool,
) -> None:
    mock = MockProviderSettings(base_url=AnyHttpUrl(f"{live_url}/v1"))
    request = replace(REQUEST, max_tokens=extra.get("max_tokens"))

    async with httpx2.AsyncClient() as upstream:
        stream = MockProvider(upstream, mock).stream(request, model="mock-small")
        chunks, error = await collect(stream)
    assert error is None
    adapter_said = check_chunks(chunks)

    raw = await stream_body(client, body("mock", include_usage=include_usage, **extra))
    gateway_said = check_stream(raw, include_usage=include_usage)

    assert gateway_said.finish_reason == adapter_said.finish_reason == finish
    same_story(adapter_said, gateway_said, include_usage=include_usage)


# --- shapes the recordings don't have ---------------------------------------------------------


class Scripted:
    """A provider whose stream is exactly ``chunks``: legal shapes that no recording has."""

    name = "openai"

    def __init__(self, *chunks: ChatChunk) -> None:
        self.chunks = chunks

    async def complete(
        self, request: ChatRequest, *, model: str, timeouts: CallTimeouts | None = None
    ) -> Any:  # pragma: no cover
        raise NotImplementedError

    async def stream(
        self, request: ChatRequest, *, model: str, timeouts: CallTimeouts | None = None
    ) -> AsyncIterator[ChatChunk]:
        for chunk in self.chunks:
            yield chunk


SCRIPTS = {
    # Some providers report the finish reason and the usage together; OpenAI's format
    # sends usage in a chunk of its own, so the gateway splits it.
    "finish-with-usage": (
        ChatChunk(content="Hi."),
        ChatChunk(finish_reason=FinishReason.STOP, usage=Usage(3, 2)),
    ),
    # The first chunk is a tool call: the role goes on it, not on a chunk of its own.
    "tool-call-first": (
        ChatChunk(tool_calls=(ToolCallDelta(index=0, id="call_1", name="f", arguments="{}"),)),
        ChatChunk(finish_reason=FinishReason.TOOL_CALLS),
        ChatChunk(usage=Usage(3, 2)),
    ),
    "refusal": (
        ChatChunk(refusal="I can't help with that."),
        ChatChunk(finish_reason=FinishReason.CONTENT_FILTER),
        ChatChunk(usage=Usage(3, 0)),
    ),
    # A provider that ignored the request for usage: nothing to relay, nothing invented.
    "no-usage": (ChatChunk(content="Hi."), ChatChunk(finish_reason=FinishReason.STOP)),
}


@pytest.mark.parametrize("script", SCRIPTS)
@pytest.mark.parametrize("include_usage", [True, False], ids=["usage", "no-usage"])
async def test_unusual_shapes_conform(
    app: FastAPI, client: httpx2.AsyncClient, script: str, include_usage: bool
) -> None:
    chunks = SCRIPTS[script]
    app.dependency_overrides[get_providers] = lambda: {"openai": Scripted(*chunks)}

    raw = await stream_body(client, body("openai", include_usage=include_usage))
    gateway_said = check_stream(raw, include_usage=include_usage)

    reported = next((c.usage for c in chunks if c.usage is not None), None)
    if include_usage and reported is not None:
        assert gateway_said.usage == {
            "prompt_tokens": reported.input_tokens,
            "completion_tokens": reported.output_tokens,
        }
    else:
        assert gateway_said.usage is None
