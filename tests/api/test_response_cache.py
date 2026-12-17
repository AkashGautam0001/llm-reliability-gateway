"""The response cache on the chat endpoint: hit, miss, bypass, what is never stored, and
that one tenant never sees another's answers. The cache is in memory here; the Redis one
has its own tests (tests/unit/test_response_cache_store.py, tests/redis/)."""

import asyncio
import dataclasses
import json
import uuid
from collections import Counter
from collections.abc import AsyncIterator
from typing import Any

import httpx2
import pytest
from fastapi import FastAPI

from gateway.api.dependencies import authenticate, get_providers
from gateway.domain import ChatChunk, ErrorCategory, FinishReason, ProviderError, Usage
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


# --- streams ------------------------------------------------------------------------------

STREAM = {"stream": True, "stream_options": {"include_usage": True}}


def events(response: httpx2.Response) -> list[str]:
    return [e.removeprefix("data: ") for e in response.text.split("\n\n") if e]


def chunks(response: httpx2.Response) -> list[dict[str, Any]]:
    payloads = events(response)
    assert payloads[-1] == "[DONE]"
    return [json.loads(p) for p in payloads[:-1]]


def shape(chunk: dict[str, Any]) -> tuple[Any, ...]:
    """What kind of chunk this is, whatever its text: its keys and its delta's keys."""
    choices = chunk["choices"]
    delta = (
        tuple(sorted(k for k, v in choices[0]["delta"].items() if v is not None)) if choices else ()
    )
    return tuple(sorted(chunk)), delta, choices[0]["finish_reason"] if choices else None


def answer(response: httpx2.Response) -> dict[str, Any]:
    """What a client assembles from the stream, less what differs on every request (id,
    created) and the cost."""
    parsed = chunks(response)
    assert len({c["id"] for c in parsed}) == 1
    usage = dict(parsed[-1]["usage"])
    usage.pop("cost_usd")
    return {
        "model": {c["model"] for c in parsed},
        "role": parsed[0]["choices"][0]["delta"]["role"],
        "content": "".join(
            c["choices"][0]["delta"].get("content") or "" for c in parsed if c["choices"]
        ),
        "finish": [c["choices"][0]["finish_reason"] for c in parsed if c["choices"]][-1],
        "usage": usage,
        "usage_only_last": all(c["usage"] is None for c in parsed[:-1]),
        "shapes": {shape(c) for c in parsed},
    }


async def test_a_streamed_repeat_replays_the_stream(
    client: httpx2.AsyncClient, provider: FakeProvider, cache: MemoryResponseCache
) -> None:
    miss = await post(client, chat(**STREAM))
    hit = await post(client, chat(**STREAM))

    assert (miss.headers["x-cache"], hit.headers["x-cache"]) == ("MISS", "HIT")
    assert len(provider.calls) == 1
    assert answer(hit) == answer(miss)
    assert answer(hit)["content"] == "Hello from the fake."
    assert {
        k: v for k, v in miss.headers.items() if k.startswith("content-") or k == "cache-control"
    } == {k: v for k, v in hit.headers.items() if k.startswith("content-") or k == "cache-control"}
    assert chunks(hit)[-1]["usage"]["cost_usd"] == "0"


async def test_a_replay_without_include_usage_has_no_usage(
    client: httpx2.AsyncClient, provider: FakeProvider, cache: MemoryResponseCache
) -> None:
    await post(client, chat(stream=True))
    hit = await post(client, chat(stream=True))

    assert hit.headers["x-cache"] == "HIT"
    assert all("usage" not in c for c in chunks(hit))


async def test_streamed_and_plain_requests_share_answers(
    client: httpx2.AsyncClient, provider: FakeProvider, cache: MemoryResponseCache
) -> None:
    await post(client, chat())
    streamed_hit = await post(client, chat(**STREAM))
    plain_hit = await post(client, chat())

    assert streamed_hit.headers["x-cache"] == plain_hit.headers["x-cache"] == "HIT"
    assert len(provider.calls) == 1
    assert answer(streamed_hit)["content"] == "Hello from the fake."


async def test_a_streamed_miss_serves_a_plain_repeat(
    client: httpx2.AsyncClient, provider: FakeProvider, cache: MemoryResponseCache
) -> None:
    await post(client, chat(**STREAM))
    hit = await post(client, chat())

    assert hit.headers["x-cache"] == "HIT"
    assert hit.json()["choices"][0]["message"]["content"] == "Hello from the fake."
    assert hit.json()["usage"]["total_tokens"] == 9
    assert len(provider.calls) == 1


@pytest.mark.parametrize(
    "stream",
    [
        (
            ChatChunk(content="Hello"),
            ProviderError(ErrorCategory.SERVER, "cut", provider="mock", status=200),
        ),
        (ChatChunk(content="Hello"), ChatChunk(usage=Usage(5, 1))),
        (ChatChunk(content="Hello"), ChatChunk(finish_reason=FinishReason.STOP)),
    ],
    ids=["cut-by-error", "no-finish-reason", "no-usage"],
)
async def test_unfinished_streams_are_never_cached(
    client: httpx2.AsyncClient,
    provider: FakeProvider,
    cache: MemoryResponseCache,
    stream: tuple[ChatChunk | ProviderError, ...],
) -> None:
    provider.chunks = stream
    first = await post(client, chat(**STREAM))
    provider.chunks = (ChatChunk(content="Again"), ChatChunk(finish_reason=FinishReason.STOP))
    second = await post(client, chat(**STREAM))

    assert first.headers["x-cache"] == second.headers["x-cache"] == "MISS"
    assert cache.entries == {}
    assert len(provider.calls) == 2


# --- coalescing ---------------------------------------------------------------------------


async def test_identical_concurrent_requests_make_one_upstream_call(
    client: httpx2.AsyncClient, provider: FakeProvider, cache: MemoryResponseCache
) -> None:
    provider.delay_s = 0.2  # long enough for all 50 to arrive while the first is out

    responses = await asyncio.gather(*(post(client, chat()) for _ in range(50)))

    assert len(provider.calls) == 1
    statuses = Counter(r.headers["x-cache"] for r in responses)
    assert statuses["MISS"] == 1
    assert statuses["COALESCED"] + statuses["HIT"] == 49
    assert statuses["COALESCED"] > 0
    answers = {r.json()["choices"][0]["message"]["content"] for r in responses}
    assert answers == {"Hello from the fake."}
    costs = Counter(r.headers["x-cost-usd"] == "0" for r in responses)
    assert costs == {True: 49, False: 1}  # only the leader's call is paid for


async def test_a_failed_shared_call_fails_every_waiter(
    client: httpx2.AsyncClient, provider: FakeProvider, cache: MemoryResponseCache
) -> None:
    provider.delay_s = 0.2
    provider.error = ProviderError(ErrorCategory.BAD_REQUEST, "no", provider="mock", status=400)

    responses = await asyncio.gather(*(client.post(URL, json=chat()) for _ in range(10)))

    assert len(provider.calls) == 1
    assert [r.status_code for r in responses] == [400] * 10
    assert Counter(r.headers["x-cache"] for r in responses) == {"MISS": 1, "COALESCED": 9}
    assert cache.entries == {}


async def test_different_requests_are_not_coalesced(
    client: httpx2.AsyncClient, provider: FakeProvider, cache: MemoryResponseCache
) -> None:
    provider.delay_s = 0.1
    bodies = [chat(messages=[{"role": "user", "content": f"q{i}"}]) for i in range(5)]

    responses = await asyncio.gather(*(post(client, body) for body in bodies))

    assert len(provider.calls) == 5
    assert {r.headers["x-cache"] for r in responses} == {"MISS"}


async def test_ineligible_requests_are_not_coalesced(
    client: httpx2.AsyncClient, provider: FakeProvider, cache: MemoryResponseCache
) -> None:
    provider.delay_s = 0.1

    await asyncio.gather(*(post(client, chat(temperature=0.7)) for _ in range(5)))

    assert len(provider.calls) == 5
