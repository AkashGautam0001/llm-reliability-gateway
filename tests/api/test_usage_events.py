"""One usage event per chat request, whatever its outcome: what the middleware hands the
publisher. A sink in memory stands in for Redis here; the publisher has its own tests
(tests/unit/test_usage_publisher.py, tests/redis/test_usage_publisher.py)."""

import dataclasses
import uuid
from collections.abc import AsyncIterator
from decimal import Decimal
from typing import Any

import httpx2
import pytest
from fastapi import FastAPI

from gateway.api.dependencies import authenticate, get_providers
from gateway.auth.principal import Scopes
from gateway.domain import ChatChunk, ErrorCategory, ProviderError
from gateway.settings import CacheSettings, Settings
from gateway.usage import UsageEvent
from tests.conftest import TEST_PRINCIPAL
from tests.fakes import FakeProvider, MemoryIdempotencyStore, MemoryResponseCache

URL = "/v1/chat/completions"


def chat(**extra: Any) -> dict[str, Any]:
    return {"model": "fast", "messages": [{"role": "user", "content": "hi"}]} | extra


class RecordingSink:
    def __init__(self) -> None:
        self.events: list[UsageEvent] = []

    def publish(self, event: UsageEvent) -> None:
        self.events.append(event)


@pytest.fixture
def settings() -> Settings:
    return Settings(_env_file=None, env="test", cache=CacheSettings(enabled=True))


@pytest.fixture
def provider(app: FastAPI) -> FakeProvider:
    provider = FakeProvider(name="mock")
    app.dependency_overrides[get_providers] = lambda: {"mock": provider}
    return provider


@pytest.fixture
async def sink(app: FastAPI, client: httpx2.AsyncClient) -> AsyncIterator[RecordingSink]:
    """Put in place of the Redis publisher once the lifespan has run, with an in-memory
    cache (off by default for the tests' alias, unless the request is eligible)."""
    sink = RecordingSink()
    app.state.usage_publisher = sink
    app.state.response_cache = MemoryResponseCache()
    yield sink


async def test_a_completion_has_one_event_with_its_usage_and_cost(
    client: httpx2.AsyncClient, provider: FakeProvider, sink: RecordingSink
) -> None:
    response = await client.post(URL, json=chat(), headers={"x-request-id": "req-1"})

    assert response.status_code == 200
    (event,) = sink.events
    assert event.request_id == "req-1"
    assert (event.tenant_id, event.key_id) == (TEST_PRINCIPAL.tenant_id, TEST_PRINCIPAL.key_id)
    assert (event.alias, event.provider, event.model) == ("fast", "mock", "mock-small")
    assert (event.status, event.error_code, event.stream) == (200, None, False)
    assert (event.input_tokens, event.output_tokens, event.usage_estimated) == (5, 4, False)
    assert event.cost_usd == Decimal(response.headers["x-cost-usd"])
    assert (event.attempts, event.fallback_used) == (1, False)
    assert event.cache_status == "BYPASS"  # temperature unset: not eligible
    assert event.latency_ms >= 0
    assert event.ttft_ms is None  # not a stream
    assert event.created_at.tzinfo is not None


async def test_every_request_gets_its_own_event_id(
    client: httpx2.AsyncClient, provider: FakeProvider, sink: RecordingSink
) -> None:
    # The same client request id twice (a client's retry, say): still two events.
    for _ in range(2):
        await client.post(URL, json=chat(), headers={"x-request-id": "same"})

    first, second = sink.events
    assert first.request_id == second.request_id == "same"
    assert first.id != second.id


async def test_an_upstream_failure_has_an_event_with_its_error(
    client: httpx2.AsyncClient, provider: FakeProvider, sink: RecordingSink
) -> None:
    provider.error = ProviderError(ErrorCategory.BAD_REQUEST, "no", provider="mock", status=400)

    response = await client.post(URL, json=chat())

    assert response.status_code == 400
    (event,) = sink.events
    assert (event.status, event.error_code) == (400, "invalid_request")
    assert (event.input_tokens, event.output_tokens) == (0, 0)
    assert event.cost_usd == 0  # nothing was used: nothing charged
    assert event.attempts == 1


async def test_a_cache_hit_has_an_event_that_costs_nothing(
    client: httpx2.AsyncClient, provider: FakeProvider, sink: RecordingSink
) -> None:
    for _ in range(2):
        assert (await client.post(URL, json=chat(temperature=0))).status_code == 200

    miss, hit = sink.events
    assert (miss.cache_status, hit.cache_status) == ("MISS", "HIT")
    assert miss.cost_usd is not None
    assert miss.cost_usd > 0
    assert hit.cost_usd == 0
    assert (hit.input_tokens, hit.output_tokens) == (5, 4)  # what the answer used, once
    assert hit.attempts == 0
    assert hit.provider is None


async def test_an_idempotent_replay_has_an_event_that_costs_nothing(
    app: FastAPI, client: httpx2.AsyncClient, provider: FakeProvider, sink: RecordingSink
) -> None:
    app.state.idempotency_store = MemoryIdempotencyStore()
    headers = {"Idempotency-Key": "k-1"}

    for _ in range(2):
        assert (await client.post(URL, json=chat(), headers=headers)).status_code == 200

    first, replay = sink.events
    assert first.cost_usd is not None
    assert first.cost_usd > 0
    assert (replay.cost_usd, replay.attempts) == (0, 0)


async def test_a_stream_has_one_event_with_its_time_to_first_token(
    client: httpx2.AsyncClient, provider: FakeProvider, sink: RecordingSink
) -> None:
    response = await client.post(URL, json=chat(stream=True))

    assert response.status_code == 200
    (event,) = sink.events
    assert (event.stream, event.status, event.error_code) == (True, 200, None)
    assert (event.input_tokens, event.output_tokens, event.usage_estimated) == (5, 4, False)
    assert event.ttft_ms is not None
    assert 0 <= event.ttft_ms <= event.latency_ms


async def test_a_stream_cut_midway_records_the_error_and_the_estimate(
    client: httpx2.AsyncClient, provider: FakeProvider, sink: RecordingSink
) -> None:
    cut = ProviderError(ErrorCategory.CONNECTION, "reset", provider="mock")
    provider.chunks = (ChatChunk(content="Hel"), cut)

    response = await client.post(URL, json=chat(stream=True))

    assert response.status_code == 200  # sent before the cut
    (event,) = sink.events
    assert (event.status, event.error_code) == (200, "upstream_error")
    assert event.usage_estimated
    assert event.output_tokens > 0


@pytest.mark.parametrize(
    ("body", "status"),
    [
        (chat(model="no-such-alias"), 404),  # names nothing that exists
        ({"model": "fast"}, 400),  # an invalid body
    ],
)
async def test_requests_that_name_no_usable_model_have_no_event(
    client: httpx2.AsyncClient,
    provider: FakeProvider,
    sink: RecordingSink,
    body: dict[str, Any],
    status: int,
) -> None:
    assert (await client.post(URL, json=body)).status_code == status
    assert sink.events == []


async def test_an_alias_outside_the_keys_scope_has_no_event(
    app: FastAPI, client: httpx2.AsyncClient, provider: FakeProvider, sink: RecordingSink
) -> None:
    narrow = dataclasses.replace(TEST_PRINCIPAL, scopes=Scopes(aliases=frozenset({"smart"})))
    app.dependency_overrides[authenticate] = lambda: narrow

    assert (await client.post(URL, json=chat())).status_code == 403
    assert sink.events == []


async def test_other_routes_have_no_event(
    client: httpx2.AsyncClient, provider: FakeProvider, sink: RecordingSink
) -> None:
    for path in ("/healthz", "/v1/models"):
        assert (await client.get(path)).status_code == 200
    assert sink.events == []


async def test_events_are_keyed_by_the_callers_tenant_and_key(
    app: FastAPI, client: httpx2.AsyncClient, provider: FakeProvider, sink: RecordingSink
) -> None:
    other = dataclasses.replace(TEST_PRINCIPAL, tenant_id=uuid.uuid4(), key_id=uuid.uuid4())
    app.dependency_overrides[authenticate] = lambda: other

    await client.post(URL, json=chat())

    (event,) = sink.events
    assert (event.tenant_id, event.key_id) == (other.tenant_id, other.key_id)
