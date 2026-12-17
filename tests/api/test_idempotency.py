"""``Idempotency-Key`` on the chat endpoint: one run per key, its answer replayed to
retries, conflicts refused, failures giving the key back. The store is in memory here;
the Lua scripts have their own tests against a real Redis (tests/redis/)."""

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
from gateway.auth.principal import Principal, Scopes
from gateway.domain import ErrorCategory, ProviderError
from gateway.idempotency import IdempotencyRecord, record_key
from tests.conftest import TEST_PRINCIPAL
from tests.fakes import FakeProvider, MemoryIdempotencyStore

URL = "/v1/chat/completions"
KEY = "8a1f6a0e-2b7c-4c1d-9a55-0d3c1e9b7f42"
BODY: dict[str, Any] = {"model": "fast", "messages": [{"role": "user", "content": "hi"}]}


@pytest.fixture
def provider(app: FastAPI) -> FakeProvider:
    provider = FakeProvider(name="mock")
    app.dependency_overrides[get_providers] = lambda: {"mock": provider}
    return provider


@pytest.fixture
async def store(app: FastAPI, client: httpx2.AsyncClient) -> AsyncIterator[MemoryIdempotencyStore]:
    """Put in place of the Redis store once the lifespan has built that."""
    store = MemoryIdempotencyStore()
    app.state.idempotency_store = store
    yield store


async def send(
    client: httpx2.AsyncClient, body: dict[str, Any] = BODY, key: str | None = KEY
) -> httpx2.Response:
    headers = {} if key is None else {"Idempotency-Key": key}
    return await client.post(URL, json=body, headers=headers)


def stored(
    store: MemoryIdempotencyStore, tenant: uuid.UUID = TEST_PRINCIPAL.tenant_id
) -> IdempotencyRecord:
    return IdempotencyRecord.model_validate_json(store.records[record_key(tenant, KEY)])


# --- one run per key ---------------------------------------------------------------------


async def test_a_retry_replays_the_first_answer_without_running(
    client: httpx2.AsyncClient, provider: FakeProvider, store: MemoryIdempotencyStore
) -> None:
    first = await send(client)
    retry = await send(client)

    assert first.status_code == retry.status_code == 200
    assert len(provider.calls) == 1
    assert retry.json() == first.json()  # the same completion, id and all
    assert retry.headers["idempotent-replayed"] == "true"
    assert "idempotent-replayed" not in first.headers
    assert first.headers["x-cost-usd"] != "0"
    assert retry.headers["x-cost-usd"] == "0"  # one charge: the replay ran nothing


async def test_the_answer_is_kept_for_a_day(
    client: httpx2.AsyncClient, provider: FakeProvider, store: MemoryIdempotencyStore
) -> None:
    first = await send(client)

    record = stored(store)
    assert record.state == "done"
    assert record.response is not None
    assert json.loads(record.response) == first.json()
    assert list(store.ttls_ms.values()) == [24 * 3600 * 1000]


async def test_the_fingerprint_ignores_json_formatting(
    client: httpx2.AsyncClient, provider: FakeProvider, store: MemoryIdempotencyStore
) -> None:
    await send(client)
    reordered = '{ "messages": [{"content": "hi", "role": "user"}],\n  "model": "fast" }'
    retry = await client.post(
        URL,
        content=reordered,
        headers={"Idempotency-Key": KEY, "Content-Type": "application/json"},
    )

    assert retry.headers["idempotent-replayed"] == "true"
    assert len(provider.calls) == 1


async def test_without_a_key_every_request_runs(
    client: httpx2.AsyncClient, provider: FakeProvider, store: MemoryIdempotencyStore
) -> None:
    await send(client, key=None)
    await send(client, key=None)

    assert len(provider.calls) == 2
    assert store.records == {}


async def test_different_keys_run_separately(
    client: httpx2.AsyncClient, provider: FakeProvider, store: MemoryIdempotencyStore
) -> None:
    await send(client, key="a")
    await send(client, key="b")

    assert len(provider.calls) == 2


# --- conflicts ------------------------------------------------------------------------------


async def test_the_same_key_with_another_body_is_refused(
    client: httpx2.AsyncClient, provider: FakeProvider, store: MemoryIdempotencyStore
) -> None:
    await send(client)
    other = await send(client, body=BODY | {"temperature": 0.5})

    assert other.status_code == 422
    assert other.json()["error"]["code"] == "idempotency_key_reused"
    assert other.headers["x-should-retry"] == "false"
    assert len(provider.calls) == 1


async def test_concurrent_duplicates_run_once_and_charge_once(
    client: httpx2.AsyncClient, provider: FakeProvider, store: MemoryIdempotencyStore
) -> None:
    provider.delay_s = 0.2

    responses = await asyncio.gather(*(send(client) for _ in range(10)))

    assert len(provider.calls) == 1
    assert Counter(r.status_code for r in responses) == {200: 1, 409: 9}
    refused = next(r for r in responses if r.status_code == 409)
    assert refused.json()["error"]["code"] == "idempotency_in_progress"
    assert refused.headers["x-should-retry"] == "true"
    assert refused.headers["retry-after"] == "1"
    (done,) = [r for r in responses if r.status_code == 200]

    retry = await send(client)

    assert retry.json() == done.json()
    assert len(provider.calls) == 1
    charged = [r for r in [*responses, retry] if r.headers.get("x-cost-usd", "0") != "0"]
    assert charged == [done]


async def test_the_claim_lasts_the_deadline_plus_a_margin(
    client: httpx2.AsyncClient, provider: FakeProvider, store: MemoryIdempotencyStore
) -> None:
    provider.delay_s = 0.2
    running = asyncio.create_task(
        client.post(URL, json=BODY, headers={"Idempotency-Key": KEY, "X-Request-Deadline": "20"})
    )
    await asyncio.sleep(0.1)

    record = stored(store)
    assert record.state == "in_progress"
    assert record.owner is not None
    assert 49_000 <= store.ttls_ms[record_key(TEST_PRINCIPAL.tenant_id, KEY)] <= 50_000
    assert (await running).status_code == 200


# --- failures give the key back ------------------------------------------------------------


async def test_a_failed_request_frees_its_key(
    client: httpx2.AsyncClient, provider: FakeProvider, store: MemoryIdempotencyStore
) -> None:
    provider.error = ProviderError(ErrorCategory.SERVER, "down", provider="mock", status=500)
    failed = await send(client)
    provider.error = None
    retry = await send(client)

    assert failed.status_code >= 500
    assert retry.status_code == 200
    assert "idempotent-replayed" not in retry.headers
    assert len(provider.calls) > 1  # the retry ran


async def test_redis_down_refuses_requests_with_a_key(
    client: httpx2.AsyncClient, provider: FakeProvider, store: MemoryIdempotencyStore
) -> None:
    store.fail = True

    refused = await send(client)
    unkeyed = await send(client, key=None)

    assert refused.status_code == 503
    assert refused.json()["error"]["code"] == "idempotency_unavailable"
    assert unkeyed.status_code == 200
    assert len(provider.calls) == 1


# --- what is refused ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "key", ["", "has space", "x" * 256, "naïve"], ids=["empty", "space", "long", "non-ascii"]
)
async def test_invalid_keys_are_refused(
    client: httpx2.AsyncClient, provider: FakeProvider, store: MemoryIdempotencyStore, key: str
) -> None:
    response = await client.post(
        URL,
        json=BODY,
        headers=[("Idempotency-Key", key.encode())],  # raw bytes: any value
    )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_idempotency_key"
    assert provider.calls == []


async def test_streams_with_a_key_are_refused(
    client: httpx2.AsyncClient, provider: FakeProvider, store: MemoryIdempotencyStore
) -> None:
    response = await send(client, body=BODY | {"stream": True})

    assert response.status_code == 400
    assert "non-streamed" in response.json()["error"]["message"]
    assert store.records == {}


# --- tenants --------------------------------------------------------------------------------


async def test_keys_are_per_tenant(
    app: FastAPI, client: httpx2.AsyncClient, provider: FakeProvider, store: MemoryIdempotencyStore
) -> None:
    await send(client)
    other = dataclasses.replace(TEST_PRINCIPAL, tenant_id=uuid.uuid4(), key_id=uuid.uuid4())
    app.dependency_overrides[authenticate] = lambda: other
    theirs = await send(client, body=BODY | {"temperature": 0.5})

    assert theirs.status_code == 200
    assert "idempotent-replayed" not in theirs.headers
    assert len(provider.calls) == 2
    assert stored(store, other.tenant_id).state == "done"


async def test_a_key_outside_its_scope_learns_nothing(
    app: FastAPI, client: httpx2.AsyncClient, provider: FakeProvider, store: MemoryIdempotencyStore
) -> None:
    await send(client)
    narrow = Principal(
        tenant_id=TEST_PRINCIPAL.tenant_id,
        tenant_name="test-tenant",
        key_id=uuid.uuid4(),
        key_prefix="111111111111",
        scopes=Scopes(aliases=frozenset({"smart"})),
    )
    app.dependency_overrides[authenticate] = lambda: narrow

    response = await send(client)

    assert response.status_code == 403
    assert response.json()["error"]["code"] == "alias_not_allowed"
