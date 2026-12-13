"""Bulkheads end to end: a slow provider must not slow down a healthy one.

The real gateway app, two real mock providers on sockets, and one shared outbound HTTP
client with a small connection pool (4), as in production, where every adapter shares
one pool. Alias ``slow`` is served by ``primary``, which answers after a delay; alias
``steady`` by ``backup``, which answers at once.

Without a bulkhead, four calls to the slow primary take every pooled connection, and a
call to the healthy backup waits in the pool queue until one comes back. With the
primary's bulkhead at 2, at most two connections are ever the primary's: the backup
always finds a free one.
"""

import asyncio
from collections.abc import AsyncIterator, Iterator

import httpx2
import pytest
from fastapi import FastAPI
from pydantic import AnyHttpUrl

from gateway.api.dependencies import get_bulkheads, get_providers, get_router
from gateway.providers.mock import MockProvider
from gateway.resilience.bulkhead import Bulkheads
from gateway.routing import Router
from gateway.routing.config import BulkheadConfig, parse_routing_config
from gateway.settings import MockProviderSettings

URL = "/v1/chat/completions"
POOL_SIZE = 4
SLOW_MS = 600
TIMEOUTS = {"connect_s": 2, "ttft_s": 2, "idle_s": 2, "total_s": 3}
SPEC = {"mock-small": {"capabilities": ["streaming"], "context_window": 16000}}

ROUTING = {
    "version": 1,
    "aliases": {
        "slow": {
            "candidates": [{"provider": "primary", "model": "mock-small", "timeouts": TIMEOUTS}]
        },
        "steady": {
            "candidates": [{"provider": "backup", "model": "mock-small", "timeouts": TIMEOUTS}]
        },
    },
    "models": {"primary": SPEC, "backup": SPEC},
    "retry": {"max_attempts": 1},
}


def chat(alias: str) -> dict[str, object]:
    return {"model": alias, "messages": [{"role": "user", "content": "Tell me"}]}


@pytest.fixture
async def shared_pool() -> AsyncIterator[httpx2.AsyncClient]:
    async with httpx2.AsyncClient(limits=httpx2.Limits(max_connections=POOL_SIZE)) as client:
        yield client


@pytest.fixture
def slow_primary(live_url: str, backup_live_url: str) -> Iterator[None]:
    with (
        httpx2.Client(base_url=live_url) as primary,
        httpx2.Client(base_url=backup_live_url) as backup,
    ):
        for admin in (primary, backup):
            admin.delete("/_mock/faults")
        primary.put("/_mock/faults", json={"latency_ms": SLOW_MS}).raise_for_status()
        yield
        primary.delete("/_mock/faults")


@pytest.fixture
def gateway(
    app: FastAPI,
    live_url: str,
    backup_live_url: str,
    shared_pool: httpx2.AsyncClient,
    slow_primary: None,
) -> Iterator[FastAPI]:
    def settings(url: str) -> MockProviderSettings:
        return MockProviderSettings(base_url=AnyHttpUrl(f"{url}/v1"))

    providers = {
        "primary": MockProvider(shared_pool, settings(live_url), name="primary"),
        "backup": MockProvider(shared_pool, settings(backup_live_url), name="backup"),
    }
    router = Router(parse_routing_config(ROUTING))
    app.dependency_overrides[get_providers] = lambda: providers
    app.dependency_overrides[get_router] = lambda: router
    yield app
    app.dependency_overrides.clear()


def use_bulkheads(app: FastAPI, primary_size: int) -> Bulkheads:
    bulkheads = Bulkheads(
        BulkheadConfig(max_concurrent=POOL_SIZE, max_wait_s=0, providers={"primary": primary_size})
    )
    app.dependency_overrides[get_bulkheads] = lambda: bulkheads
    return bulkheads


async def steady_latency_under_slow_load(client: httpx2.AsyncClient) -> tuple[float, list[int]]:
    """Fill the pool with calls to the slow alias, then time one call to the steady one."""
    slow = [asyncio.create_task(client.post(URL, json=chat("slow"))) for _ in range(POOL_SIZE)]
    await asyncio.sleep(0.15)  # the slow calls are now holding their connections

    loop = asyncio.get_running_loop()
    start = loop.time()
    response = await client.post(URL, json=chat("steady"))
    elapsed = loop.time() - start
    assert response.status_code == 200, response.text

    statuses = [r.status_code for r in await asyncio.gather(*slow)]
    return elapsed, statuses


async def test_without_a_bulkhead_a_slow_provider_slows_the_healthy_one(
    gateway: FastAPI, client: httpx2.AsyncClient
) -> None:
    """The control: shows the problem is real, so the next test proves something."""
    use_bulkheads(gateway, primary_size=100)  # effectively no limit

    elapsed, statuses = await steady_latency_under_slow_load(client)

    assert statuses == [200] * POOL_SIZE
    assert elapsed >= (SLOW_MS / 1000) / 2  # queued behind the slow calls' connections


async def test_with_a_bulkhead_a_slow_provider_leaves_the_healthy_one_alone(
    gateway: FastAPI, client: httpx2.AsyncClient
) -> None:
    bulkheads = use_bulkheads(gateway, primary_size=2)

    elapsed, statuses = await steady_latency_under_slow_load(client)

    assert elapsed < (SLOW_MS / 1000) / 3  # never waited for a connection
    # Two slow calls got the primary's slots; the rest were turned away at once
    # (503: their only candidate was busy) instead of queuing for the whole pool.
    assert sorted(statuses) == [200, 200, 503, 503]
    assert bulkheads.in_use() == {"primary": 0, "backup": 0}
