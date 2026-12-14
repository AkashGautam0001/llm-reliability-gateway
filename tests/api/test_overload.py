"""Load shedding through the real app: fast 503s for the excess, bounded latency for the rest.

The backend is a fake with fixed capacity: it serves ``CAPACITY`` calls at a time, each
taking ``SERVICE_S``, and makes the others queue, as a real provider (or our connection
pool) does. A burst of ``BURST`` requests arrives at once, far more than it can serve.

* Without a limit, every request is admitted and queues for the backend: the last ones
  wait for all the others, and latency grows with the burst.
* With the gateway admitting ``CAPACITY`` at a time and a short queue, the excess gets an
  immediate 503 and every admitted request finishes within about one queue wait plus one
  service time, however big the burst.
"""

import asyncio
import io
import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx2
from fastapi import FastAPI

from gateway.api.dependencies import get_providers
from gateway.domain import ChatRequest, ChatResult
from gateway.main import create_app
from gateway.providers import CallTimeouts
from gateway.settings import OverloadSettings, Settings
from tests.conftest import skip_auth
from tests.fakes import FakeProvider

URL = "/v1/chat/completions"
CHAT: dict[str, Any] = {"model": "fast", "messages": [{"role": "user", "content": "hi"}]}
CAPACITY = 4
SERVICE_S = 0.05
BURST = 60
MAX_WAIT_S = 0.1


class FixedCapacity(FakeProvider):
    """Serves ``CAPACITY`` calls at a time, each taking ``SERVICE_S``; the rest wait."""

    def __init__(self) -> None:
        super().__init__(name="mock")
        self._slots = asyncio.Semaphore(CAPACITY)

    async def complete(
        self, request: ChatRequest, *, model: str, timeouts: CallTimeouts | None = None
    ) -> ChatResult:
        async with self._slots:
            await asyncio.sleep(SERVICE_S)
            return await super().complete(request, model=model, timeouts=timeouts)


@asynccontextmanager
async def gateway(overload: OverloadSettings) -> AsyncIterator[tuple[FastAPI, httpx2.AsyncClient]]:
    app = skip_auth(create_app(Settings(_env_file=None, env="test", overload=overload)))
    backend = FixedCapacity()
    app.dependency_overrides[get_providers] = lambda: {"mock": backend}
    transport = httpx2.ASGITransport(app=app)
    async with (
        app.router.lifespan_context(app),
        httpx2.AsyncClient(transport=transport, base_url="http://testserver") as client,
    ):
        yield app, client


async def timed(client: httpx2.AsyncClient) -> tuple[int, float, httpx2.Response]:
    loop = asyncio.get_running_loop()
    start = loop.time()
    response = await client.post(URL, json=CHAT)
    return response.status_code, loop.time() - start, response


async def burst(client: httpx2.AsyncClient) -> list[tuple[int, float, httpx2.Response]]:
    return list(await asyncio.gather(*(timed(client) for _ in range(BURST))))


def p99(latencies: list[float]) -> float:
    ordered = sorted(latencies)
    return ordered[min(len(ordered) - 1, round(0.99 * (len(ordered) - 1)))]


async def test_without_a_limit_latency_grows_with_the_burst() -> None:
    """The control: shows the collapse is real, so the next test proves something."""
    unlimited = OverloadSettings(max_in_flight=10_000, max_queue=0, max_wait_s=0)
    async with gateway(unlimited) as (_, client):
        results = await burst(client)

    assert {status for status, _, _ in results} == {200}
    # 60 requests through 4 slots of 50 ms: the last wait for 14 rounds before theirs.
    assert p99([latency for _, latency, _ in results]) >= (BURST / CAPACITY - 2) * SERVICE_S


async def test_under_overload_the_excess_is_shed_fast_and_the_rest_stay_fast() -> None:
    limited = OverloadSettings(
        max_in_flight=CAPACITY, max_queue=CAPACITY, max_wait_s=MAX_WAIT_S, retry_after_s=1
    )
    async with gateway(limited) as (app, client):
        results = await burst(client)
        admission = app.state.admission
        assert (admission.in_flight, admission.queued) == (0, 0)  # every slot came back

    admitted = [latency for status, latency, _ in results if status == 200]
    shed = [(latency, response) for status, latency, response in results if status == 503]
    assert len(admitted) + len(shed) == BURST
    assert CAPACITY <= len(admitted) < BURST / 2
    # Admitted: at most one queue wait, then one service time (plus overhead).
    assert p99(admitted) < MAX_WAIT_S + SERVICE_S + 0.1
    # Shed: at once, or after at most one queue wait. Never after the whole burst.
    assert max(latency for latency, _ in shed) < MAX_WAIT_S + 0.1
    for _, response in shed:
        assert response.json()["error"]["code"] == "overloaded"
        assert response.headers["retry-after"] == "1"
        assert response.headers["x-request-id"]


async def test_health_checks_answer_while_the_gateway_is_full() -> None:
    full = OverloadSettings(max_in_flight=1, max_queue=0, max_wait_s=0)
    async with gateway(full) as (app, client):
        await app.state.admission.try_acquire()  # the one slot is taken

        assert (await client.post(URL, json=CHAT)).status_code == 503
        assert (await client.get("/healthz")).status_code == 200


async def test_a_shed_request_is_in_the_access_log() -> None:
    full = OverloadSettings(max_in_flight=1, max_queue=0, max_wait_s=0)
    async with gateway(full) as (app, client):
        [handler] = logging.getLogger().handlers
        assert isinstance(handler, logging.StreamHandler)
        buffer = io.StringIO()
        handler.setStream(buffer)
        await app.state.admission.try_acquire()

        response = await client.post(URL, json=CHAT)

    [access] = [
        record
        for record in map(json.loads, buffer.getvalue().splitlines())
        if record["logger"] == "gateway.access"
    ]
    assert (access["status"], access["error_code"]) == (503, "overloaded")
    assert access["request_id"] == response.headers["x-request-id"]
