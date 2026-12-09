"""MockProvider: success and every error category, against the real mock where possible.

Three kinds of upstream:
* the mock app in-process (ASGITransport): real responses and injected HTTP faults;
* ``httpx2.MockTransport``: failures the in-process mock can't produce (network errors,
  content-policy bodies, missing usage), and inspecting exactly what we send;
* the mock on a real socket (``live_url``): timeouts and dropped connections.
"""

import json
import time
from collections.abc import AsyncIterator, Callable
from typing import Any

import httpx2
import pytest
from fastapi import FastAPI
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
from gateway.main import create_app
from gateway.providers import Provider
from gateway.providers.http import create_http_client
from gateway.providers.mock import MockProvider
from gateway.settings import HttpClientSettings, MockProviderSettings, Settings
from mock_provider.app import create_app as create_mock_app

SETTINGS = MockProviderSettings(base_url=AnyHttpUrl("http://mock/v1"))
REQUEST = ChatRequest(model="fast", messages=(Message(role=Role.USER, content=(TextPart("hi"),)),))


async def complete(provider: Provider, request: ChatRequest = REQUEST) -> ChatResult:
    """Called through the protocol: mypy checks MockProvider is a Provider here."""
    return await provider.complete(request, model="mock-small")


async def fails(provider: Provider) -> ProviderError:
    with pytest.raises(ProviderError) as exc_info:
        await complete(provider)
    return exc_info.value


# --- against the mock app, in-process ----------------------------------------------------------


@pytest.fixture
def mock_app() -> FastAPI:
    return create_mock_app()


def in_process(mock_app: FastAPI, **headers: str) -> httpx2.AsyncClient:
    """A client wired to the mock app; ``headers`` become X-Mock-* fault headers."""
    return httpx2.AsyncClient(
        transport=httpx2.ASGITransport(app=mock_app),
        headers={f"x-mock-{k.replace('_', '-')}": v for k, v in headers.items()},
    )


async def test_success(mock_app: FastAPI) -> None:
    async with in_process(mock_app) as client:
        result = await complete(MockProvider(client, SETTINGS))

    assert result.content
    assert result.model == "mock-small"
    assert result.finish_reason is FinishReason.STOP
    assert result.usage.input_tokens > 0
    assert result.usage.output_tokens > 0
    assert result.provider_response_id is not None
    assert result.provider_response_id.startswith("chatcmpl-")


async def test_max_tokens_reaches_the_mock(mock_app: FastAPI) -> None:
    request = ChatRequest(model="fast", messages=REQUEST.messages, max_tokens=1)

    async with in_process(mock_app) as client:
        result = await complete(MockProvider(client, SETTINGS), request)

    assert result.finish_reason is FinishReason.LENGTH
    assert result.usage.output_tokens == 1


@pytest.mark.parametrize(
    ("status", "category"),
    [
        (400, ErrorCategory.BAD_REQUEST),
        (401, ErrorCategory.AUTH),
        (403, ErrorCategory.AUTH),
        (404, ErrorCategory.BAD_REQUEST),
        (408, ErrorCategory.TIMEOUT),
        (500, ErrorCategory.SERVER),
        (502, ErrorCategory.SERVER),
        (503, ErrorCategory.SERVER),
        (504, ErrorCategory.SERVER),
    ],
)
async def test_injected_status(mock_app: FastAPI, status: int, category: ErrorCategory) -> None:
    async with in_process(mock_app, status=str(status)) as client:
        error = await fails(MockProvider(client, SETTINGS))

    assert error.category is category
    assert error.status == status
    assert error.message == "Injected fault."
    assert error.provider == "mock"


async def test_rate_limit_carries_retry_after(mock_app: FastAPI) -> None:
    async with in_process(mock_app, status="429", retry_after="2") as client:
        error = await fails(MockProvider(client, SETTINGS))

    assert error.category is ErrorCategory.RATE_LIMITED
    assert error.retry_after_s == 2.0


async def test_malformed_body(mock_app: FastAPI) -> None:
    async with in_process(mock_app, failure="malformed") as client:
        error = await fails(MockProvider(client, SETTINGS))

    assert error.category is ErrorCategory.MALFORMED
    assert error.status == 200


async def test_named_scenario(mock_app: FastAPI) -> None:
    """The mock's scenario presets drive the adapter too."""
    async with in_process(mock_app) as client:
        await client.post("http://mock/_mock/scenario", json={"name": "rate_limited"})
        error = await fails(MockProvider(client, SETTINGS))

    assert error.category is ErrorCategory.RATE_LIMITED


# --- against a fake transport ----------------------------------------------------------------


def fake(handler: Callable[[httpx2.Request], httpx2.Response]) -> httpx2.AsyncClient:
    return httpx2.AsyncClient(transport=httpx2.MockTransport(handler))


def raising(exc: Exception) -> Callable[[httpx2.Request], httpx2.Response]:
    def handler(request: httpx2.Request) -> httpx2.Response:
        raise exc

    return handler


@pytest.mark.parametrize(
    ("exc", "category"),
    [
        (httpx2.ConnectError("connection refused"), ErrorCategory.CONNECTION),
        (httpx2.ReadError("connection reset by peer"), ErrorCategory.CONNECTION),
        (httpx2.ReadTimeout("timed out"), ErrorCategory.TIMEOUT),
        (httpx2.PoolTimeout("no free connection"), ErrorCategory.TIMEOUT),
    ],
)
async def test_network_failures(exc: Exception, category: ErrorCategory) -> None:
    async with fake(raising(exc)) as client:
        error = await fails(MockProvider(client, SETTINGS))

    assert error.category is category
    assert error.__cause__ is exc  # the original stays attached, for the logs


async def test_content_policy() -> None:
    body = {"error": {"message": "flagged", "code": "content_policy_violation"}}

    async with fake(lambda _: httpx2.Response(400, json=body)) as client:
        error = await fails(MockProvider(client, SETTINGS))

    assert error.category is ErrorCategory.CONTENT_POLICY


async def test_success_without_usage_is_malformed() -> None:
    body = {
        "id": "x",
        "created": 0,
        "model": "m",
        "choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
    }

    async with fake(lambda _: httpx2.Response(200, json=body)) as client:
        error = await fails(MockProvider(client, SETTINGS))

    assert error.category is ErrorCategory.MALFORMED


class Recorder:
    """Answers like the mock would and keeps every request it saw."""

    def __init__(self) -> None:
        self.requests: list[httpx2.Request] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        return httpx2.Response(
            200,
            json={
                "id": "x",
                "created": 0,
                "model": "m",
                "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )


async def test_what_is_sent() -> None:
    recorder = Recorder()
    settings = MockProviderSettings(base_url=AnyHttpUrl("http://mock:9000/v1/"), timeout_s=7)

    async with create_http_client(HttpClientSettings(connect_timeout_s=2)) as base:
        client = httpx2.AsyncClient(transport=httpx2.MockTransport(recorder), timeout=base.timeout)
        async with client:
            await complete(MockProvider(client, settings))

    (sent,) = recorder.requests
    assert sent.method == "POST"
    assert str(sent.url) == "http://mock:9000/v1/chat/completions"  # no double slash
    assert json.loads(sent.content) == {
        "model": "mock-small",
        "messages": [{"role": "user", "content": "hi"}],
    }
    assert "authorization" not in sent.headers
    # The provider's read timeout, the shared client's connect timeout.
    timeout: dict[str, Any] = sent.extensions["timeout"]
    assert timeout["read"] == 7
    assert timeout["connect"] == 2


async def test_api_key_becomes_a_bearer_token() -> None:
    recorder = Recorder()
    settings = MockProviderSettings(base_url=AnyHttpUrl("http://mock/v1"), api_key=SecretStr("k-1"))

    async with fake(recorder) as client:
        await complete(MockProvider(client, settings))

    assert recorder.requests[0].headers["authorization"] == "Bearer k-1"


async def test_name_and_streaming_stub() -> None:
    async with httpx2.AsyncClient() as client:
        provider = MockProvider(client, SETTINGS, name="mock-b")

        assert provider.name == "mock-b"
        with pytest.raises(NotImplementedError, match="T30"):
            provider.stream(REQUEST, model="m")


# --- against the mock on a real socket ---------------------------------------------------------


@pytest.fixture
async def live_client() -> AsyncIterator[httpx2.AsyncClient]:
    async with create_http_client(HttpClientSettings(connect_timeout_s=1)) as client:
        yield client


def live_settings(url: str, timeout_s: float = 5) -> MockProviderSettings:
    return MockProviderSettings(base_url=AnyHttpUrl(f"{url}/v1"), timeout_s=timeout_s)


async def test_live_success(live_client: httpx2.AsyncClient, live_url: str) -> None:
    result = await complete(MockProvider(live_client, live_settings(live_url)))

    assert result.finish_reason is FinishReason.STOP


async def test_live_hang_times_out(live_client: httpx2.AsyncClient, live_url: str) -> None:
    live_client.headers["x-mock-failure"] = "hang"
    provider = MockProvider(live_client, live_settings(live_url, timeout_s=0.3))

    start = time.perf_counter()
    error = await fails(provider)
    elapsed = time.perf_counter() - start

    assert error.category is ErrorCategory.TIMEOUT
    assert elapsed < 3  # the provider's timeout fired, not some default


async def test_live_reset_is_a_connection_error(
    live_client: httpx2.AsyncClient, live_url: str
) -> None:
    live_client.headers["x-mock-failure"] = "reset"

    error = await fails(MockProvider(live_client, live_settings(live_url)))

    assert error.category is ErrorCategory.CONNECTION


async def test_nothing_listening_is_a_connection_error(live_client: httpx2.AsyncClient) -> None:
    # Port 9 (discard) on localhost: nothing listens there on a dev machine or in CI.
    error = await fails(MockProvider(live_client, live_settings("http://127.0.0.1:9")))

    assert error.category in {ErrorCategory.CONNECTION, ErrorCategory.TIMEOUT}


# --- the shared client's lifecycle ---------------------------------------------------------


async def test_lifespan_owns_one_shared_client() -> None:
    app = create_app(Settings(_env_file=None, env="test"))

    async with app.router.lifespan_context(app):
        client = app.state.http_client
        assert isinstance(client, httpx2.AsyncClient)
        assert not client.is_closed
        assert client.timeout.connect == 5.0
        assert client.follow_redirects is False

    assert client.is_closed
