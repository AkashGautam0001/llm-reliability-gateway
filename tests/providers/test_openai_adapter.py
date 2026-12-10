"""OpenAIProvider against recorded OpenAI responses. No network: every request is answered
by ``httpx2.MockTransport`` from a fixture file.

The fixtures (``tests/fixtures/openai/``) follow OpenAI's documented status codes, headers
and error bodies. Error fixtures are ``{"status", "headers", "body" | "text"}``.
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

from gateway.api.dependencies import get_providers
from gateway.domain import (
    ChatRequest,
    ErrorCategory,
    FinishReason,
    Message,
    ProviderError,
    Role,
    TextPart,
)
from gateway.main import create_app
from gateway.providers import Provider
from gateway.providers.openai import MissingAPIKeyError, OpenAIProvider
from gateway.providers.openai_compat import retry_after_from
from gateway.settings import OpenAISettings, Settings

FIXTURES = Path(__file__).parents[1] / "fixtures" / "openai"
KEY = "sk-test-0123456789abcdef"
SETTINGS = OpenAISettings(api_key=SecretStr(KEY))
REQUEST = ChatRequest(model="fast", messages=(Message(role=Role.USER, content=(TextPart("hi"),)),))


class Replay:
    """A transport handler that answers every request with one recorded response."""

    def __init__(self, fixture: str) -> None:
        self.recorded = json.loads((FIXTURES / fixture).read_text(encoding="utf-8"))
        self.requests: list[httpx2.Request] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        if "status" in self.recorded:
            content = (
                json.dumps(self.recorded["body"]).encode()
                if "body" in self.recorded
                else self.recorded["text"].encode()
            )
            return httpx2.Response(
                self.recorded["status"], headers=self.recorded["headers"], content=content
            )
        return httpx2.Response(200, json=self.recorded, headers={"x-request-id": "req_ok"})


async def call(replay: Replay, settings: OpenAISettings = SETTINGS) -> Any:
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(replay)) as client:
        provider: Provider = OpenAIProvider(client, settings)  # checked by mypy as a Provider
        return await provider.complete(REQUEST, model="gpt-4o-mini")


async def fails(fixture: str) -> ProviderError:
    with pytest.raises(ProviderError) as exc_info:
        await call(Replay(fixture))
    return exc_info.value


# --- configuration -------------------------------------------------------------------------


@pytest.mark.parametrize("key", [None, ""], ids=["missing", "empty"])
def test_a_key_is_required(key: str | None) -> None:
    settings = OpenAISettings(api_key=None if key is None else SecretStr(key))

    with pytest.raises(MissingAPIKeyError, match="GATEWAY_OPENAI__API_KEY"):
        OpenAIProvider(httpx2.AsyncClient(), settings)


async def test_what_is_sent() -> None:
    replay = Replay("responses/completion.json")

    await call(replay)

    (sent,) = replay.requests
    assert str(sent.url) == "https://api.openai.com/v1/chat/completions"
    assert sent.headers["authorization"] == f"Bearer {KEY}"
    assert "openai-organization" not in sent.headers
    assert "openai-project" not in sent.headers
    assert json.loads(sent.content) == {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "hi"}],
    }


async def test_organization_project_and_base_url() -> None:
    replay = Replay("responses/completion.json")
    settings = OpenAISettings(
        api_key=SecretStr(KEY),
        organization="org-abc",
        project="proj_123",
        base_url="https://llm-proxy.internal/openai/v1/",  # type: ignore[arg-type]
    )

    await call(replay, settings)

    (sent,) = replay.requests
    assert str(sent.url) == "https://llm-proxy.internal/openai/v1/chat/completions"
    assert sent.headers["openai-organization"] == "org-abc"
    assert sent.headers["openai-project"] == "proj_123"


def test_name_and_streaming_stub() -> None:
    provider = OpenAIProvider(httpx2.AsyncClient(), SETTINGS)

    assert provider.name == "openai"
    with pytest.raises(NotImplementedError, match=r"OpenAIProvider\.stream\(\) arrives in T30"):
        provider.stream(REQUEST, model="m")


# --- recorded successes ----------------------------------------------------------------------


async def test_completion() -> None:
    result = await call(Replay("responses/completion.json"))

    assert result.content == "Hello! How can I assist you today?"
    assert result.model == "gpt-4o-2024-08-06"
    assert result.finish_reason is FinishReason.STOP
    assert (result.usage.input_tokens, result.usage.output_tokens) == (19, 10)
    assert result.provider_response_id == "chatcmpl-B9MBs8CjcvOU2jLn4n570S5qMJKcT"


async def test_tool_call() -> None:
    result = await call(Replay("responses/tool_call_completion.json"))

    assert result.finish_reason is FinishReason.TOOL_CALLS
    (tool_call,) = result.tool_calls
    assert tool_call.name == "get_current_weather"
    assert json.loads(tool_call.arguments) == {"location": "Boston, MA"}


async def test_refusal_with_fields_we_do_not_model() -> None:
    """Newer fields (annotations, token details, service_tier) are ignored, not fatal."""
    result = await call(Replay("responses/refusal.json"))

    assert result.content is None
    assert result.refusal == "I'm sorry, I can't help with that request."
    assert result.usage.total_tokens == 42


async def test_truncated_by_max_tokens() -> None:
    result = await call(Replay("responses/length.json"))

    assert result.finish_reason is FinishReason.LENGTH


# --- recorded errors ----------------------------------------------------------------------

ERRORS = {
    "invalid_api_key": (ErrorCategory.AUTH, 401, None),
    "insufficient_quota": (ErrorCategory.AUTH, 429, None),
    "rate_limit_exceeded": (ErrorCategory.RATE_LIMITED, 429, 1.25),
    "context_length_exceeded": (ErrorCategory.BAD_REQUEST, 400, None),
    "model_not_found": (ErrorCategory.BAD_REQUEST, 404, None),
    "content_policy_violation": (ErrorCategory.CONTENT_POLICY, 400, None),
    "server_error": (ErrorCategory.SERVER, 500, None),
    "overloaded": (ErrorCategory.SERVER, 503, None),
    "bad_gateway_html": (ErrorCategory.SERVER, 502, None),
}


@pytest.mark.parametrize(("fixture", "expected"), ERRORS.items(), ids=ERRORS.keys())
async def test_recorded_error(
    fixture: str, expected: tuple[ErrorCategory, int, float | None]
) -> None:
    category, status, retry_after_s = expected
    recorded = json.loads((FIXTURES / "errors" / f"{fixture}.json").read_text("utf-8"))

    error = await fails(f"errors/{fixture}.json")

    assert error.category is category
    assert error.status == status
    assert error.provider == "openai"
    assert error.retry_after_s == retry_after_s
    assert error.upstream_request_id == recorded["headers"].get("x-request-id")
    if "body" in recorded:
        assert error.message == recorded["body"]["error"]["message"]
    else:
        assert error.message == "Bad Gateway"  # HTML from a proxy: fall back to the reason


async def test_our_key_never_appears_in_an_error() -> None:
    error = await fails("errors/invalid_api_key.json")

    assert KEY not in error.message
    assert KEY not in repr(error)


@pytest.mark.parametrize(
    ("headers", "expected"),
    [
        ({"retry-after-ms": "1250", "retry-after": "2"}, 1.25),
        ({"retry-after-ms": "soon", "retry-after": "2"}, 2.0),
        ({"retry-after": "3"}, 3.0),
        ({}, None),
    ],
    ids=["ms-wins", "bad-ms-falls-back", "seconds-only", "none"],
)
def test_retry_after_from(headers: dict[str, str], expected: float | None) -> None:
    assert retry_after_from(httpx2.Headers(headers)) == expected


# --- wired into the gateway ----------------------------------------------------------------


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    routing = tmp_path / "routing.yaml"
    routing.write_text(
        "version: 1\naliases:\n  fast:\n    candidates:\n"
        "      - { provider: openai, model: gpt-4o-mini }\n",
        encoding="utf-8",
    )
    return Settings(_env_file=None, env="test", openai=SETTINGS, routing_config=routing)


async def test_not_registered_without_a_key() -> None:
    """No key: no adapter, so the default config (mock only) still starts."""
    app = create_app(Settings(_env_file=None, env="test"))

    async with app.router.lifespan_context(app):
        assert set(app.state.providers) == {"mock"}


@pytest.fixture
def replay(app: FastAPI) -> Iterator[Replay]:
    replay = Replay("responses/completion.json")
    client = httpx2.AsyncClient(transport=httpx2.MockTransport(replay))
    app.dependency_overrides[get_providers] = lambda: {"openai": OpenAIProvider(client, SETTINGS)}
    yield replay
    app.dependency_overrides.clear()


async def test_lifespan_registers_openai_when_keyed(app: FastAPI) -> None:
    async with app.router.lifespan_context(app):
        assert set(app.state.providers) == {"mock", "openai"}
        assert app.state.router.config.aliases["fast"].candidates[0].provider == "openai"


async def test_sdk_through_the_gateway_to_recorded_openai(
    client: httpx2.AsyncClient, replay: Replay
) -> None:
    sdk = openai.AsyncOpenAI(
        base_url="http://testserver/v1", api_key="gateway-key", http_client=client, max_retries=0
    )

    raw = await sdk.chat.completions.with_raw_response.create(
        model="fast", messages=[{"role": "user", "content": "hi"}]
    )

    completion = raw.parse()
    assert completion.choices[0].message.content == "Hello! How can I assist you today?"
    assert completion.model == "gpt-4o-2024-08-06"
    assert raw.headers["x-gateway-provider"] == "openai"
    assert raw.headers["x-gateway-model"] == "gpt-4o-mini"
    # The gateway sent OpenAI *its* key, not the client's.
    assert replay.requests[0].headers["authorization"] == f"Bearer {KEY}"
