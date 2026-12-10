"""The public contract of ``GET /v1/models`` and ``GET /v1/models/{model}``.

Black-box, like ``test_chat_completions.py``: HTTP in, HTTP out, no overrides. The
gateway runs with the repo's ``config/routing.yaml`` (aliases ``fast`` and ``smart``).
"""

import time

import httpx2
import openai
import pytest
from pydantic import AnyHttpUrl

from gateway.settings import MockProviderSettings, Settings

ERROR_KEYS = {"type", "code", "message", "request_id", "retryable"}


@pytest.fixture
def settings(live_url: str) -> Settings:
    return Settings(
        _env_file=None, env="test", mock=MockProviderSettings(base_url=AnyHttpUrl(f"{live_url}/v1"))
    )


@pytest.fixture
def sdk(client: httpx2.AsyncClient) -> openai.AsyncOpenAI:
    return openai.AsyncOpenAI(
        base_url="http://testserver/v1", api_key="gateway-key", http_client=client, max_retries=0
    )


async def test_list(client: httpx2.AsyncClient) -> None:
    response = await client.get("/v1/models")

    assert response.status_code == 200
    assert response.headers["content-type"] == "application/json"
    assert response.headers["x-request-id"]
    body = response.json()
    assert body["object"] == "list"
    assert [model["id"] for model in body["data"]] == ["fast", "smart"]  # sorted
    for model in body["data"]:
        assert set(model) == {"id", "object", "created", "owned_by"}
        assert model["object"] == "model"
        assert model["owned_by"] == "llm-reliability-gateway"  # aliases don't reveal the provider
        assert abs(model["created"] - time.time()) < 60


async def test_created_is_stable_between_calls(client: httpx2.AsyncClient) -> None:
    first = (await client.get("/v1/models")).json()
    second = (await client.get("/v1/models")).json()

    assert first == second


async def test_retrieve(client: httpx2.AsyncClient) -> None:
    listed = (await client.get("/v1/models")).json()["data"]

    response = await client.get("/v1/models/smart")

    assert response.status_code == 200
    assert response.json() == next(m for m in listed if m["id"] == "smart")


async def test_retrieve_unknown_model(client: httpx2.AsyncClient) -> None:
    response = await client.get("/v1/models/gpt-4o")

    assert response.status_code == 404
    assert response.headers["x-should-retry"] == "false"
    error = response.json()["error"]
    assert set(error) == ERROR_KEYS
    assert (error["type"], error["code"], error["retryable"]) == (
        "invalid_request_error",
        "model_not_found",
        False,
    )
    assert error["message"] == "The model 'gpt-4o' does not exist."
    assert error["request_id"] == response.headers["x-request-id"]


@pytest.mark.parametrize(
    ("method", "path"), [("POST", "/v1/models"), ("DELETE", "/v1/models/fast")]
)
async def test_read_only(client: httpx2.AsyncClient, method: str, path: str) -> None:
    response = await client.request(method, path)

    assert response.status_code == 405
    assert response.json()["error"]["code"] == "method_not_allowed"


async def test_sdk_list_and_retrieve(sdk: openai.AsyncOpenAI) -> None:
    page = await sdk.models.list()

    assert [model.id for model in page.data] == ["fast", "smart"]
    assert (await sdk.models.retrieve("fast")).id == "fast"
    with pytest.raises(openai.NotFoundError) as exc_info:
        await sdk.models.retrieve("nope")
    assert exc_info.value.code == "model_not_found"


async def test_every_listed_model_works_for_chat(sdk: openai.AsyncOpenAI) -> None:
    """What /v1/models advertises, /v1/chat/completions serves."""
    async for model in sdk.models.list():
        completion = await sdk.chat.completions.create(
            model=model.id, messages=[{"role": "user", "content": "hi"}]
        )
        assert completion.choices[0].message.content
