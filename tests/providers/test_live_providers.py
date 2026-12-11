"""The adapters against the real provider APIs. Opt-in: ``uv run pytest --live -m live --no-cov``.

Skipped unless pytest runs with ``--live`` (see ``tests/conftest.py``), so CI needs no
secrets. With ``--live``, a provider's tests still skip if its key isn't configured
(``GATEWAY_OPENAI__API_KEY`` / ``GATEWAY_ANTHROPIC__API_KEY``, in the shell or ``.env``).

What these catch that recorded fixtures can't: the provider changing its API. The last
test compares each recorded response with a live one, so a stale fixture is found here,
not in production. Cost: a few short calls (well under a cent); the bad-key and
unknown-model calls are free.
"""

import json
from collections.abc import AsyncIterator, Callable, Iterator
from dataclasses import dataclass
from typing import Any

import httpx2
import pytest
from pydantic import SecretStr

from gateway.domain import (
    ChatRequest,
    ErrorCategory,
    FinishReason,
    Message,
    ProviderError,
    Role,
    TextPart,
    ToolSpec,
)
from gateway.providers import Provider
from gateway.providers.anthropic import AnthropicProvider
from gateway.providers.openai import OpenAIProvider
from gateway.settings import ProviderSettings, Settings
from tests.replay import FIXTURES, load

pytestmark = pytest.mark.live


@dataclass(frozen=True)
class Live:
    name: str
    build: Callable[[httpx2.AsyncClient, Any], Provider]
    settings: ProviderSettings
    model: str  # a small, cheap model
    recorded_text: str  # the recorded plain-answer fixture this provider's live answer must match


@pytest.fixture(scope="session")
def live_settings() -> Settings:
    """Read once, from the real environment and .env. Session-scoped, so it runs before the
    per-test `clean_env` fixture empties the GATEWAY_ variables."""
    return Settings()


@pytest.fixture(params=["openai", "anthropic"])
def live(request: pytest.FixtureRequest, live_settings: Settings) -> Live:
    providers = {
        "openai": Live(
            "openai",
            OpenAIProvider,
            live_settings.openai,
            "gpt-4o-mini",
            "openai/responses/completion.json",
        ),
        "anthropic": Live(
            "anthropic",
            AnthropicProvider,
            live_settings.anthropic,
            "claude-haiku-5-5",
            "anthropic/responses/message.json",
        ),
    }
    chosen = providers[request.param]
    if chosen.settings.api_key is None:
        pytest.skip(f"no key: set GATEWAY_{chosen.name.upper()}__API_KEY")
    return chosen


class Recorder:
    """Keeps the raw JSON of every response, via an httpx event hook."""

    def __init__(self) -> None:
        self.bodies: list[Any] = []

    async def __call__(self, response: httpx2.Response) -> None:
        await response.aread()  # read now; the client reuses the bytes afterwards
        self.bodies.append(response.json())


@pytest.fixture
def recorder() -> Recorder:
    return Recorder()


@pytest.fixture
async def client(recorder: Recorder) -> AsyncIterator[httpx2.AsyncClient]:
    async with httpx2.AsyncClient(timeout=60, event_hooks={"response": [recorder]}) as client:
        yield client


def ask(text: str, **options: Any) -> ChatRequest:
    return ChatRequest(
        model="live",
        messages=(Message(role=Role.USER, content=(TextPart(text),)),),
        **options,
    )


async def test_text(live: Live, client: httpx2.AsyncClient) -> None:
    provider = live.build(client, live.settings)

    result = await provider.complete(
        ask("Reply with the single word: OK", max_tokens=20), model=live.model
    )

    assert result.finish_reason in (FinishReason.STOP, FinishReason.LENGTH)
    assert result.content
    assert result.usage.input_tokens > 0
    assert result.usage.output_tokens > 0
    assert result.provider_response_id


async def test_stream(live: Live, client: httpx2.AsyncClient) -> None:
    if live.name == "anthropic":
        pytest.skip("Anthropic streaming arrives in T32")
    provider = live.build(client, live.settings)

    chunks = [
        chunk
        async for chunk in provider.stream(
            ask("Count from 1 to 5.", max_tokens=30), model=live.model
        )
    ]

    assert len([c for c in chunks if c.content]) > 1  # really streamed in pieces
    assert any(c.finish_reason is not None for c in chunks)
    assert chunks[-1].usage is not None  # stream_options.include_usage was honoured
    assert chunks[-1].usage.output_tokens > 0


async def test_tool_call(live: Live, client: httpx2.AsyncClient) -> None:
    provider = live.build(client, live.settings)
    weather = ToolSpec(
        name="get_weather",
        description="Current weather for a city.",
        parameters={
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    )

    result = await provider.complete(
        ask(
            "What's the weather in Paris?", tools=(weather,), tool_choice="required", max_tokens=200
        ),
        model=live.model,
    )

    assert result.tool_calls, f"expected a tool call, got {result}"
    call = result.tool_calls[0]
    assert call.name == "get_weather"
    assert isinstance(json.loads(call.arguments), dict)


async def test_bad_key_is_auth(live: Live, client: httpx2.AsyncClient) -> None:
    settings = live.settings.model_copy(update={"api_key": SecretStr("sk-invalid-live-test")})
    provider = live.build(client, settings)

    with pytest.raises(ProviderError) as exc_info:
        await provider.complete(ask("hi"), model=live.model)

    assert exc_info.value.category is ErrorCategory.AUTH
    assert exc_info.value.status == 401
    assert exc_info.value.upstream_request_id


async def test_unknown_model_is_bad_request(live: Live, client: httpx2.AsyncClient) -> None:
    provider = live.build(client, live.settings)

    with pytest.raises(ProviderError) as exc_info:
        await provider.complete(ask("hi"), model="no-such-model-live-test")

    assert exc_info.value.category is ErrorCategory.BAD_REQUEST
    assert exc_info.value.status == 404


def paths(value: Any, prefix: str = "") -> Iterator[str]:
    """Every key path in a JSON value, e.g. ``choices.0.message.content``. Lists are
    represented by their first item."""
    if isinstance(value, dict):
        for key, item in value.items():
            yield f"{prefix}{key}"
            yield from paths(item, f"{prefix}{key}.")
    elif isinstance(value, list) and value:
        yield from paths(value[0], f"{prefix}0.")


async def test_recorded_fixture_still_matches_the_live_api(
    live: Live, client: httpx2.AsyncClient, recorder: Recorder
) -> None:
    """Drift check: every field in our recording must still exist in a live response.
    A failure means the fixture is stale; re-record it from the live body printed here."""
    provider = live.build(client, live.settings)

    await provider.complete(ask("Say hello.", max_tokens=20), model=live.model)

    (live_body,) = recorder.bodies
    missing = set(paths(load(FIXTURES / live.recorded_text))) - set(paths(live_body))
    assert not missing, f"{sorted(missing)} gone from the live API. Live body:\n{live_body}"
