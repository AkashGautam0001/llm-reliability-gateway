from collections.abc import AsyncIterator

import httpx2
import openai
import pytest
from fastapi import FastAPI

from mock_provider.app import create_app
from mock_provider.completions import complete, count_tokens
from mock_provider.schemas import ChatCompletionRequest, Message

FIXED_TIME = 1_765_000_000


@pytest.fixture
def mock_app() -> FastAPI:
    return create_app(clock=lambda: FIXED_TIME)


@pytest.fixture
async def mock_client(mock_app: FastAPI) -> AsyncIterator[httpx2.AsyncClient]:
    transport = httpx2.ASGITransport(app=mock_app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://mock") as client:
        yield client


@pytest.fixture
async def sdk(mock_client: httpx2.AsyncClient) -> openai.AsyncOpenAI:
    """The real OpenAI SDK, talking to the mock in-process."""
    return openai.AsyncOpenAI(
        base_url="http://mock/v1", api_key="test-key", http_client=mock_client, max_retries=0
    )


def request(text: str = "hello there", **extra: object) -> ChatCompletionRequest:
    return ChatCompletionRequest.model_validate(
        {"model": "mock-small", "messages": [{"role": "user", "content": text}], **extra}
    )


async def test_openai_sdk_gets_a_valid_completion(sdk: openai.AsyncOpenAI) -> None:
    completion = await sdk.chat.completions.create(
        model="mock-small",
        messages=[
            {"role": "system", "content": "You are terse."},
            {"role": "user", "content": "Say hi"},
        ],
    )

    assert completion.object == "chat.completion"
    assert completion.model == "mock-small"
    assert completion.created == FIXED_TIME
    assert completion.id.startswith("chatcmpl-mock-")
    [choice] = completion.choices
    assert choice.message.role == "assistant"
    assert choice.message.content == "Mock reply to: Say hi"
    assert choice.finish_reason == "stop"
    assert completion.usage is not None
    assert completion.usage.prompt_tokens == 5  # "You are terse." + "Say hi"
    assert completion.usage.completion_tokens == 5
    assert completion.usage.total_tokens == 10


async def test_same_request_same_response(sdk: openai.AsyncOpenAI) -> None:
    async def ask() -> str:
        completion = await sdk.chat.completions.create(
            model="mock-small", messages=[{"role": "user", "content": "repeat me"}]
        )
        return completion.model_dump_json()

    assert await ask() == await ask()


async def test_max_tokens_truncates_with_finish_reason_length(sdk: openai.AsyncOpenAI) -> None:
    completion = await sdk.chat.completions.create(
        model="mock-small",
        messages=[{"role": "user", "content": "one two three four five"}],
        max_tokens=3,
    )

    [choice] = completion.choices
    assert choice.message.content == "Mock reply to:"
    assert choice.finish_reason == "length"
    assert completion.usage is not None
    assert completion.usage.completion_tokens == 3


async def test_invalid_request_is_an_openai_style_400(sdk: openai.AsyncOpenAI) -> None:
    with pytest.raises(openai.BadRequestError) as exc_info:
        await sdk.chat.completions.create(model="mock-small", messages=[])

    assert exc_info.value.status_code == 400
    assert exc_info.value.type == "invalid_request_error"
    assert "messages" in exc_info.value.message


async def test_healthz(mock_client: httpx2.AsyncClient) -> None:
    response = await mock_client.get("/healthz")

    assert response.json() == {"status": "ok"}


def test_content_parts_are_read_as_text() -> None:
    message = Message(
        role="user",
        content=[
            {"type": "text", "text": "look at"},
            {"type": "image_url", "image_url": {"url": "https://example.com/x.png"}},
            {"type": "text", "text": "this"},
        ],
    )

    assert message.text() == "look at this"


def test_missing_content_counts_as_empty() -> None:
    assert Message(role="assistant", content=None).text() == ""


def test_reply_without_a_user_message() -> None:
    req = ChatCompletionRequest.model_validate(
        {"model": "m", "messages": [{"role": "system", "content": "rules"}]}
    )

    assert complete(req, created=0).choices[0].message.content == "Mock reply to:"


def test_different_requests_get_different_ids() -> None:
    assert complete(request("a"), created=0).id != complete(request("b"), created=0).id


def test_max_completion_tokens_wins_over_max_tokens() -> None:
    req = request("one two three", max_tokens=10, max_completion_tokens=2)

    assert complete(req, created=0).choices[0].message.content == "Mock reply"


def test_count_tokens_is_word_based() -> None:
    assert count_tokens("  one two\nthree ") == 3
    assert count_tokens("") == 0
