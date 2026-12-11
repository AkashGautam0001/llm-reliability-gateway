"""The provider contract: what every adapter must do, whoever is behind it.

One suite, parametrized over every adapter. Each adapter maps the same *scenarios*
("a plain answer", "rate limited", "server overloaded"...) to its own recorded fixture,
and the suite checks the same promises for all of them:

* successes become a usable ``ChatResult`` (text or tool calls, usage, a response id);
* every failure is a ``ProviderError`` with the right category; nothing else escapes;
* the upstream's status, Retry-After and request id are kept for logs and retries;
* our API key never ends up in an error.

Adapter-specific behaviour (translation details, OpenAI's quota code, Anthropic's
cached tokens) is tested next to each adapter; this file is the common floor. A new
adapter joins by adding one ``Adapter`` entry with fixtures for every scenario.
"""

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx2
import pytest
from pydantic import AnyHttpUrl, SecretStr

from gateway.domain import (
    ChatRequest,
    ChatResult,
    ErrorCategory,
    FinishReason,
    Message,
    ProviderError,
    Role,
    TextPart,
)
from gateway.providers import Provider
from gateway.providers.anthropic import AnthropicProvider
from gateway.providers.mock import MockProvider
from gateway.providers.openai import OpenAIProvider
from gateway.settings import AnthropicSettings, MockProviderSettings, OpenAISettings
from tests.replay import FIXTURES, Replay, load

KEY = "sk-contract-0123456789abcdef"
REQUEST = ChatRequest(
    model="fast",
    messages=(Message(role=Role.USER, content=(TextPart("What is the capital of France?"),)),),
)

SUCCESSES: Mapping[str, FinishReason] = {
    "text": FinishReason.STOP,
    "tool_call": FinishReason.TOOL_CALLS,
    "truncated": FinishReason.LENGTH,
}
FAILURES: Mapping[str, ErrorCategory] = {
    "bad_key": ErrorCategory.AUTH,
    "rate_limited": ErrorCategory.RATE_LIMITED,
    "server_error": ErrorCategory.SERVER,
    "overloaded": ErrorCategory.SERVER,
    "bad_request": ErrorCategory.BAD_REQUEST,
}


@dataclass(frozen=True)
class Adapter:
    name: str
    build: Callable[[httpx2.AsyncClient], Provider]
    fixtures: Path
    scenarios: Mapping[str, str]  # scenario -> fixture file, relative to `fixtures`
    request_id_header: str
    keyed: bool = True

    def fixture(self, scenario: str) -> Path:
        return self.fixtures / self.scenarios[scenario]


OPENAI_SCENARIOS = {
    "text": "responses/completion.json",
    "tool_call": "responses/tool_call_completion.json",
    "truncated": "responses/length.json",
    "bad_key": "errors/invalid_api_key.json",
    "rate_limited": "errors/rate_limit_exceeded.json",
    "server_error": "errors/server_error.json",
    "overloaded": "errors/overloaded.json",
    "bad_request": "errors/context_length_exceeded.json",
}

ADAPTERS = [
    Adapter(
        name="mock",
        # Our mock speaks OpenAI's format, so OpenAI's recordings apply to it too.
        build=lambda client: MockProvider(
            client, MockProviderSettings(base_url=AnyHttpUrl("http://mock/v1"))
        ),
        fixtures=FIXTURES / "openai",
        scenarios=OPENAI_SCENARIOS,
        request_id_header="x-request-id",
        keyed=False,
    ),
    Adapter(
        name="openai",
        build=lambda client: OpenAIProvider(client, OpenAISettings(api_key=SecretStr(KEY))),
        fixtures=FIXTURES / "openai",
        scenarios=OPENAI_SCENARIOS,
        request_id_header="x-request-id",
    ),
    Adapter(
        name="anthropic",
        build=lambda client: AnthropicProvider(client, AnthropicSettings(api_key=SecretStr(KEY))),
        fixtures=FIXTURES / "anthropic",
        scenarios={
            "text": "responses/message.json",
            "tool_call": "responses/tool_use.json",
            "truncated": "responses/max_tokens.json",
            "bad_key": "errors/authentication_error.json",
            "rate_limited": "errors/rate_limit_error.json",
            "server_error": "errors/api_error.json",
            "overloaded": "errors/overloaded_error.json",
            "bad_request": "errors/invalid_request_error.json",
        },
        request_id_header="request-id",
    ),
]


@pytest.fixture(params=ADAPTERS, ids=[a.name for a in ADAPTERS])
def adapter(request: pytest.FixtureRequest) -> Adapter:
    chosen: Adapter = request.param
    return chosen


async def complete(adapter: Adapter, handler: Callable[[httpx2.Request], Any]) -> ChatResult:
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as client:
        return await adapter.build(client).complete(REQUEST, model="contract-model")


async def failure(adapter: Adapter, handler: Callable[[httpx2.Request], Any]) -> ProviderError:
    """Run a call that must fail. Any exception other than ProviderError fails the test."""
    with pytest.raises(ProviderError) as exc_info:
        await complete(adapter, handler)
    error = exc_info.value
    assert error.provider == adapter.name
    assert KEY not in error.message
    assert KEY not in repr(error)
    return error


# --- the suite covers every scenario for every adapter ----------------------------------


def test_every_adapter_has_a_fixture_for_every_scenario(adapter: Adapter) -> None:
    assert set(adapter.scenarios) == set(SUCCESSES) | set(FAILURES)
    for scenario in adapter.scenarios:
        assert adapter.fixture(scenario).is_file(), scenario


def test_recorded_fixtures_are_well_formed() -> None:
    """Golden files are code too: a broken one should fail here, clearly, not mid-test."""
    paths = sorted(FIXTURES.glob("*/*/*.json"))
    assert paths
    for path in paths:
        recorded = load(path)
        assert isinstance(recorded, dict), path
        if path.parent.name == "errors":
            assert set(recorded) in ({"status", "headers", "body"}, {"status", "headers", "text"})
            assert 400 <= recorded["status"] <= 599, path
            if "body" in recorded:
                assert isinstance(recorded["body"]["error"]["message"], str), path


def test_recorded_streams_are_well_formed() -> None:
    """Recorded SSE bodies are byte-exact: every event is one `data:` line (Anthropic's
    named after an `event:` line) and a blank line, and a stream ends properly ([DONE],
    or Anthropic's message_stop) unless it records a failure."""
    endings = {"openai": "data: [DONE]", "anthropic": "event: message_stop"}
    paths = sorted(FIXTURES.glob("*/streams/*.sse"))
    assert {path.parent.parent.name for path in paths} == set(endings)
    for path in paths:
        body = path.read_bytes().decode("utf-8")
        assert body.endswith("\n\n"), path  # an editor or hook trimmed it
        assert "\r" not in body, path
        events = body.removesuffix("\n\n").split("\n\n")
        for event in events:
            *names, data = event.split("\n")
            assert data.startswith("data: "), (path, event)
            assert all(name.startswith("event: ") for name in names), (path, event)
        if path.stem not in {"error_mid_stream", "truncated"}:
            assert events[-1].startswith(endings[path.parent.parent.name]), path


# --- what goes out -------------------------------------------------------------------------


async def test_request_is_a_json_post_naming_the_model(adapter: Adapter) -> None:
    replay = Replay(adapter.fixture("text"))

    await complete(adapter, replay)

    (sent,) = replay.requests
    assert sent.method == "POST"
    assert sent.headers["content-type"] == "application/json"
    body = replay.sent_json
    assert body["model"] == "contract-model"  # the router's choice, not the client's alias
    assert "What is the capital of France?" in json.dumps(body)
    sent_headers = " ".join(sent.headers.values())
    assert (KEY in sent_headers) is adapter.keyed


# --- successes ----------------------------------------------------------------------------


@pytest.mark.parametrize("scenario", SUCCESSES)
async def test_success(adapter: Adapter, scenario: str) -> None:
    result = await complete(adapter, Replay(adapter.fixture(scenario)))

    assert result.finish_reason is SUCCESSES[scenario]
    assert result.content or result.tool_calls
    assert result.model
    assert result.provider_response_id
    assert result.usage.input_tokens > 0
    assert result.usage.output_tokens > 0
    for call in result.tool_calls:
        assert call.id
        assert call.name
        assert isinstance(json.loads(call.arguments), dict)  # OpenAI's form: JSON text
    assert bool(result.tool_calls) is (scenario == "tool_call")


# --- recorded failures --------------------------------------------------------------------


@pytest.mark.parametrize("scenario", FAILURES)
async def test_recorded_failure(adapter: Adapter, scenario: str) -> None:
    recorded = load(adapter.fixture(scenario))

    error = await failure(adapter, Replay(adapter.fixture(scenario)))

    assert error.category is FAILURES[scenario]
    assert error.status == recorded["status"]
    assert error.message == recorded["body"]["error"]["message"]
    assert error.upstream_request_id == recorded["headers"][adapter.request_id_header]
    if scenario == "rate_limited":
        assert error.retry_after_s is not None
        assert error.retry_after_s > 0


# --- failures every upstream can have ------------------------------------------------------


def respond(status: int, content: bytes = b"", **headers: str) -> Callable[..., httpx2.Response]:
    return lambda request: httpx2.Response(status, content=content, headers=headers)


def raise_(exc_type: type[httpx2.RequestError]) -> Callable[[httpx2.Request], httpx2.Response]:
    def handler(request: httpx2.Request) -> httpx2.Response:
        raise exc_type("simulated", request=request)

    return handler


GENERIC: Mapping[str, tuple[Callable[[httpx2.Request], Any], ErrorCategory]] = {
    "html-502-from-a-proxy": (
        respond(502, b"<html>Bad Gateway</html>", **{"content-type": "text/html"}),
        ErrorCategory.SERVER,
    ),
    "empty-500": (respond(500), ErrorCategory.SERVER),
    "garbage-200": (respond(200, b"not json"), ErrorCategory.MALFORMED),
    "wrong-json-200": (respond(200, b'{"hello": "world"}'), ErrorCategory.MALFORMED),
    "redirect": (respond(302, location="https://elsewhere.example/"), ErrorCategory.MALFORMED),
    "connection-refused": (raise_(httpx2.ConnectError), ErrorCategory.CONNECTION),
    "connection-dropped": (raise_(httpx2.RemoteProtocolError), ErrorCategory.CONNECTION),
    "read-timeout": (raise_(httpx2.ReadTimeout), ErrorCategory.TIMEOUT),
    "connect-timeout": (raise_(httpx2.ConnectTimeout), ErrorCategory.TIMEOUT),
}


@pytest.mark.parametrize("case", GENERIC)
async def test_generic_failure(adapter: Adapter, case: str) -> None:
    handler, category = GENERIC[case]

    error = await failure(adapter, handler)

    assert error.category is category
