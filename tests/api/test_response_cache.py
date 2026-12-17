"""The response cache on the chat endpoint: hit, miss, bypass, what is never stored, and
that one tenant never sees another's answers. The cache is in memory here; the Redis one
has its own tests (tests/unit/test_response_cache_store.py, tests/redis/)."""

import dataclasses
import uuid
from collections.abc import AsyncIterator
from typing import Any

import httpx2
import pytest
from fastapi import FastAPI

from gateway.api.dependencies import authenticate, get_providers
from gateway.domain import ErrorCategory, ProviderError
from gateway.settings import CacheSettings, Settings
from tests.conftest import TEST_PRINCIPAL
from tests.fakes import FakeProvider, MemoryResponseCache

URL = "/v1/chat/completions"


def chat(*, model: str = "fast", **extra: Any) -> dict[str, Any]:
    """A request the shipped config caches: alias "fast", temperature 0."""
    body = {"model": model, "messages": [{"role": "user", "content": "hi"}], "temperature": 0}
    return body | extra


@pytest.fixture
def settings() -> Settings:
    return Settings(_env_file=None, env="test", cache=CacheSettings(enabled=True))


@pytest.fixture
def provider(app: FastAPI) -> FakeProvider:
    provider = FakeProvider(name="mock")
    app.dependency_overrides[get_providers] = lambda: {"mock": provider}
    return provider


@pytest.fixture
async def cache(app: FastAPI, client: httpx2.AsyncClient) -> AsyncIterator[MemoryResponseCache]:
    """Put in place of the Redis cache once the lifespan has built that."""
    cache = MemoryResponseCache()
    app.state.response_cache = cache
    yield cache


async def post(client: httpx2.AsyncClient, body: dict[str, Any], **headers: str) -> httpx2.Response:
    response = await client.post(URL, json=body, headers=headers)
    assert response.status_code == 200, response.text
    return response


async def test_a_repeat_is_a_hit_that_costs_nothing(
    client: httpx2.AsyncClient, provider: FakeProvider, cache: MemoryResponseCache
) -> None:
    miss = await post(client, chat())
    hit = await post(client, chat())

    assert miss.headers["x-cache"] == "MISS"
    assert hit.headers["x-cache"] == "HIT"
    assert len(provider.calls) == 1
    assert hit.headers["x-cost-usd"] == "0"
    assert "x-attempts" not in hit.headers  # nothing was called upstream
    first, second = miss.json(), hit.json()
    assert second["usage"]["cost_usd"] == "0"
    assert second["choices"] == first["choices"]
    assert second["model"] == first["model"]
    assert second["usage"]["total_tokens"] == first["usage"]["total_tokens"]
    assert second["id"] != first["id"]  # a new completion, not a replayed one


async def test_entries_expire_after_the_aliases_ttl(
    client: httpx2.AsyncClient, provider: FakeProvider, cache: MemoryResponseCache
) -> None:
    await post(client, chat())

    assert list(cache.ttls.values()) == [3600]  # config/routing.yaml: fast, ttl_s 3600


async def test_a_different_request_is_a_miss(
    client: httpx2.AsyncClient, provider: FakeProvider, cache: MemoryResponseCache
) -> None:
    await post(client, chat())
    other = await post(client, chat(messages=[{"role": "user", "content": "hello"}]))

    assert other.headers["x-cache"] == "MISS"
    assert len(provider.calls) == 2


@pytest.mark.parametrize(
    ("body", "headers"),
    [
        (chat(), {"Cache-Control": "no-cache"}),
        (chat(temperature=0.7), {}),
        ({k: v for k, v in chat().items() if k != "temperature"}, {}),
        (chat(model="smart"), {}),  # caching is off for "smart"
        (
            chat(tools=[{"type": "function", "function": {"name": "f"}}]),
            {"X-Cache-Opt-In": "true"},
        ),
    ],
    ids=["no-cache", "sampled", "default-temperature", "alias-off", "tools"],
)
async def test_ineligible_requests_bypass_the_cache(
    client: httpx2.AsyncClient,
    provider: FakeProvider,
    cache: MemoryResponseCache,
    body: dict[str, Any],
    headers: dict[str, str],
) -> None:
    first = await post(client, body, **headers)
    second = await post(client, body, **headers)

    assert first.headers["x-cache"] == second.headers["x-cache"] == "BYPASS"
    assert len(provider.calls) == 2
    assert cache.entries == {}


async def test_no_cache_skips_a_cached_answer(
    client: httpx2.AsyncClient, provider: FakeProvider, cache: MemoryResponseCache
) -> None:
    await post(client, chat())
    fresh = await post(client, chat(), **{"Cache-Control": "no-cache"})

    assert fresh.headers["x-cache"] == "BYPASS"
    assert len(provider.calls) == 2


async def test_opt_in_caches_a_sampled_request(
    client: httpx2.AsyncClient, provider: FakeProvider, cache: MemoryResponseCache
) -> None:
    await post(client, chat(temperature=0.7), **{"X-Cache-Opt-In": "true"})
    hit = await post(client, chat(temperature=0.7), **{"X-Cache-Opt-In": "true"})

    assert hit.headers["x-cache"] == "HIT"
    assert len(provider.calls) == 1


async def test_errors_are_never_cached(
    client: httpx2.AsyncClient, provider: FakeProvider, cache: MemoryResponseCache
) -> None:
    provider.error = ProviderError(ErrorCategory.BAD_REQUEST, "no", provider="mock", status=400)
    failed = await client.post(URL, json=chat())
    provider.error = None
    retried = await post(client, chat())

    assert failed.status_code == 400
    assert failed.headers["x-cache"] == "MISS"
    assert retried.headers["x-cache"] == "MISS"  # the error left nothing behind
    assert len(provider.calls) == 2


async def test_streams_dont_use_the_cache(
    client: httpx2.AsyncClient, provider: FakeProvider, cache: MemoryResponseCache
) -> None:
    response = await post(client, chat(stream=True))

    assert "x-cache" not in response.headers
    assert cache.entries == {}


async def test_one_tenant_never_gets_anothers_answer(
    app: FastAPI, client: httpx2.AsyncClient, provider: FakeProvider, cache: MemoryResponseCache
) -> None:
    await post(client, chat())
    other = dataclasses.replace(TEST_PRINCIPAL, tenant_id=uuid.uuid4(), key_id=uuid.uuid4())
    app.dependency_overrides[authenticate] = lambda: other
    probe = await post(client, chat())

    assert probe.headers["x-cache"] == "MISS"
    assert len(provider.calls) == 2
    assert len(cache.entries) == 2
    tenants = {key.split(":")[1] for key in cache.entries}
    assert tenants == {str(TEST_PRINCIPAL.tenant_id), str(other.tenant_id)}


async def test_a_failing_cache_fails_open(
    client: httpx2.AsyncClient, provider: FakeProvider, cache: MemoryResponseCache
) -> None:
    cache.fail = True
    responses = [await post(client, chat()) for _ in range(2)]

    assert [r.headers["x-cache"] for r in responses] == ["MISS", "MISS"]
    assert len(provider.calls) == 2


async def test_without_a_cache_there_is_no_header(
    app: FastAPI, client: httpx2.AsyncClient, provider: FakeProvider
) -> None:
    app.state.response_cache = None
    response = await post(client, chat())

    assert "x-cache" not in response.headers
