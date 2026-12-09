"""POST /v1/chat/completions: with a fake provider, then end to end with the OpenAI SDK."""

import io
import json
import logging
import time
from collections.abc import AsyncIterator, Iterator
from typing import Any

import httpx2
import openai
import pytest
from fastapi import FastAPI
from pydantic import AnyHttpUrl

from gateway.api.chat import MOCK_MODEL
from gateway.api.dependencies import get_provider
from gateway.api.errors import gateway_error_for
from gateway.domain import (
    ChatChunk,
    ChatRequest,
    ChatResult,
    ErrorCategory,
    FinishReason,
    ProviderError,
    ToolCall,
    Usage,
)
from gateway.settings import LimitsSettings, MockProviderSettings, Settings

URL = "/v1/chat/completions"


def chat(**extra: Any) -> dict[str, Any]:
    return {"model": "fast", "messages": [{"role": "user", "content": "hi"}], **extra}


class FakeProvider:
    """Records each call; returns ``result`` or raises ``error``."""

    def __init__(self, result: ChatResult | None = None, error: ProviderError | None = None):
        self.result = result or ChatResult(
            model="mock-small-v1",
            content="Hello from the fake.",
            finish_reason=FinishReason.STOP,
            usage=Usage(5, 4),
        )
        self.error = error
        self.calls: list[tuple[ChatRequest, str]] = []

    @property
    def name(self) -> str:
        return "fake"

    async def complete(self, request: ChatRequest, *, model: str) -> ChatResult:
        self.calls.append((request, model))
        if self.error is not None:
            raise self.error
        return self.result

    def stream(self, request: ChatRequest, *, model: str) -> AsyncIterator[ChatChunk]:
        raise NotImplementedError


@pytest.fixture
def settings() -> Settings:
    return Settings(_env_file=None, env="test", limits=LimitsSettings(max_messages=3))


@pytest.fixture
def fake(app: FastAPI) -> Iterator[FakeProvider]:
    provider = FakeProvider()
    app.dependency_overrides[get_provider] = lambda: provider
    yield provider
    app.dependency_overrides.clear()


# --- the route, with a fake provider ---------------------------------------------------------


async def test_success(client: httpx2.AsyncClient, fake: FakeProvider) -> None:
    before = int(time.time())

    response = await client.post(URL, json=chat())

    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "chat.completion"
    assert body["id"].startswith("chatcmpl-")
    assert before <= body["created"] <= int(time.time())
    assert body["model"] == "mock-small-v1"  # the model that answered, not the alias
    assert body["choices"] == [
        {
            "index": 0,
            "message": {
                "role": "assistant",
                "content": "Hello from the fake.",
                "tool_calls": None,
                "refusal": None,
            },
            "finish_reason": "stop",
            "logprobs": None,
        }
    ]
    assert body["usage"] == {"prompt_tokens": 5, "completion_tokens": 4, "total_tokens": 9}


async def test_provider_gets_the_domain_request_and_the_hard_wired_model(
    client: httpx2.AsyncClient, fake: FakeProvider
) -> None:
    await client.post(URL, json=chat(temperature=0.3, max_completion_tokens=20))

    ((request, model),) = fake.calls
    assert model == MOCK_MODEL
    assert request.model == "fast"  # the alias stays on the request
    assert request.temperature == 0.3
    assert request.max_tokens == 20


async def test_each_completion_gets_its_own_id(
    client: httpx2.AsyncClient, fake: FakeProvider
) -> None:
    first = (await client.post(URL, json=chat())).json()["id"]
    second = (await client.post(URL, json=chat())).json()["id"]

    assert first != second


async def test_streaming_is_refused_for_now(client: httpx2.AsyncClient, fake: FakeProvider) -> None:
    response = await client.post(URL, json=chat(stream=True))

    assert response.status_code == 400
    assert "stream" in response.json()["error"]["message"]
    assert fake.calls == []


@pytest.mark.parametrize(
    ("payload", "code"),
    [
        (chat(temperature=5), "invalid_request"),
        (
            {"model": "fast", "messages": [{"role": "user", "content": "x"}] * 4},
            "too_many_messages",
        ),
    ],
    ids=["schema", "limits"],
)
async def test_invalid_requests_never_reach_the_provider(
    client: httpx2.AsyncClient, fake: FakeProvider, payload: dict[str, Any], code: str
) -> None:
    response = await client.post(URL, json=payload)

    assert response.status_code == 400
    assert response.json()["error"]["code"] == code
    assert fake.calls == []


@pytest.mark.parametrize(
    ("category", "status", "code", "retryable"),
    [
        (ErrorCategory.TIMEOUT, 504, "upstream_timeout", True),
        (ErrorCategory.CONNECTION, 502, "upstream_error", True),
        (ErrorCategory.SERVER, 502, "upstream_error", True),
        (ErrorCategory.MALFORMED, 502, "upstream_error", True),
        (ErrorCategory.RATE_LIMITED, 503, "upstream_rate_limited", True),
        (ErrorCategory.BAD_REQUEST, 400, "invalid_request", False),
        (ErrorCategory.CONTENT_POLICY, 400, "content_policy_violation", False),
        (ErrorCategory.AUTH, 500, "internal_error", False),
    ],
)
async def test_provider_errors_become_gateway_errors(
    client: httpx2.AsyncClient,
    fake: FakeProvider,
    category: ErrorCategory,
    status: int,
    code: str,
    retryable: bool,
) -> None:
    fake.error = ProviderError(category, "secret upstream detail", provider="fake", status=418)

    response = await client.post(URL, json=chat())

    assert response.status_code == status
    error = response.json()["error"]
    assert error["code"] == code
    assert error["retryable"] is retryable
    assert error["request_id"] == response.headers["x-request-id"]
    assert "secret upstream detail" not in response.text  # stays in the logs


def test_every_category_is_mapped() -> None:
    for category in ErrorCategory:
        gateway_error_for(ProviderError(category, "x", provider="p"))


@pytest.fixture
def log_buffer(app: FastAPI) -> io.StringIO:
    """Capture the app's JSON logs. Set up here, not in the test body: during the test,
    pytest adds its own handler to the root logger."""
    [handler] = logging.getLogger().handlers
    assert isinstance(handler, logging.StreamHandler)
    buffer = io.StringIO()
    handler.setStream(buffer)
    return buffer


async def test_provider_error_details_go_to_the_logs(
    client: httpx2.AsyncClient, fake: FakeProvider, log_buffer: io.StringIO
) -> None:
    fake.error = ProviderError(ErrorCategory.SERVER, "db on fire", provider="fake", status=500)

    response = await client.post(URL, json=chat())

    records = [json.loads(line) for line in log_buffer.getvalue().splitlines()]
    (logged,) = [r for r in records if r["event"] == "provider_error"]
    assert logged["provider"] == "fake"
    assert logged["category"] == "server"
    assert logged["upstream_status"] == 500
    assert logged["detail"] == "db on fire"
    assert logged["request_id"] == response.headers["x-request-id"]
    (access,) = [r for r in records if r["event"] == "request"]
    assert access["error_code"] == "upstream_error"


async def test_upstream_retry_after_is_passed_on(
    client: httpx2.AsyncClient, fake: FakeProvider
) -> None:
    fake.error = ProviderError(
        ErrorCategory.RATE_LIMITED, "slow down", provider="fake", retry_after_s=1.2
    )

    response = await client.post(URL, json=chat())

    assert response.headers["retry-after"] == "2"  # rounded up to whole seconds


async def test_tool_calls_come_back(client: httpx2.AsyncClient, fake: FakeProvider) -> None:
    fake.result = ChatResult(
        model="m",
        content=None,
        finish_reason=FinishReason.TOOL_CALLS,
        usage=Usage(1, 1),
        tool_calls=(ToolCall(id="call_1", name="lookup", arguments='{"q": 1}'),),
    )

    body = (await client.post(URL, json=chat())).json()

    assert body["choices"][0]["finish_reason"] == "tool_calls"
    assert body["choices"][0]["message"]["tool_calls"] == [
        {
            "id": "call_1",
            "type": "function",
            "function": {"name": "lookup", "arguments": '{"q": 1}'},
        }
    ]


async def test_wrong_method(client: httpx2.AsyncClient) -> None:
    response = await client.get(URL)

    assert response.status_code == 405
    assert response.json()["error"]["code"] == "method_not_allowed"


# --- end to end: OpenAI SDK → gateway → mock on a real socket -------------------------------


class TestEndToEnd:
    """No fakes: the app's own lifespan client and MockProvider call the live mock."""

    @pytest.fixture
    def settings(self, live_url: str) -> Settings:
        return Settings(
            _env_file=None,
            env="test",
            mock=MockProviderSettings(base_url=AnyHttpUrl(f"{live_url}/v1"), timeout_s=5),
        )

    @pytest.fixture
    def sdk(self, client: httpx2.AsyncClient) -> openai.AsyncOpenAI:
        return openai.AsyncOpenAI(
            base_url="http://testserver/v1", api_key="unused", http_client=client, max_retries=0
        )

    @pytest.fixture
    async def scenario(self, live_url: str) -> AsyncIterator[httpx2.AsyncClient]:
        """Lets a test switch the live mock's scenario; always back to healthy after."""
        async with httpx2.AsyncClient(base_url=live_url) as admin:
            yield admin
            await admin.delete("/_mock/scenario")

    async def test_the_openai_sdk_works_through_the_gateway(self, sdk: openai.AsyncOpenAI) -> None:
        completion = await sdk.chat.completions.create(
            model="fast",
            messages=[
                {"role": "system", "content": "be brief"},
                {"role": "user", "content": "hello gateway"},
            ],
            max_completion_tokens=50,
        )

        assert completion.id.startswith("chatcmpl-")
        assert completion.model == "mock-small"
        assert completion.choices[0].message.content
        assert completion.choices[0].finish_reason == "stop"
        assert completion.usage is not None
        assert completion.usage.total_tokens > 0

    async def test_upstream_outage_reaches_the_sdk_as_a_502(
        self, sdk: openai.AsyncOpenAI, scenario: httpx2.AsyncClient
    ) -> None:
        await scenario.post("/_mock/scenario", json={"name": "primary_down"})

        with pytest.raises(openai.APIStatusError) as exc_info:
            await sdk.chat.completions.create(
                model="fast", messages=[{"role": "user", "content": "hi"}]
            )

        assert exc_info.value.status_code == 502
        assert exc_info.value.code == "upstream_error"

    async def test_upstream_rate_limit_reaches_the_sdk_as_a_503(
        self, sdk: openai.AsyncOpenAI, scenario: httpx2.AsyncClient
    ) -> None:
        await scenario.post("/_mock/scenario", json={"name": "rate_limited"})

        with pytest.raises(openai.InternalServerError) as exc_info:
            await sdk.chat.completions.create(
                model="fast", messages=[{"role": "user", "content": "hi"}]
            )

        assert exc_info.value.status_code == 503
        assert exc_info.value.response.headers["retry-after"] == "2"

    async def test_bad_request_reaches_the_sdk_as_a_400(self, sdk: openai.AsyncOpenAI) -> None:
        with pytest.raises(openai.BadRequestError) as exc_info:
            await sdk.chat.completions.create(
                model="fast", messages=[{"role": "user", "content": "hi"}], temperature=7
            )

        assert exc_info.value.code == "invalid_request"
