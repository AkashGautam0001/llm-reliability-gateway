"""X-Request-Deadline through the API: parsed once, fixed on the app's clock, and reachable
from anywhere in the call path through the request context."""

import io
import json
import logging
from collections.abc import AsyncIterator, Iterator

import httpx2
import pytest
from fastapi import FastAPI

from gateway.api.dependencies import get_clock, get_providers
from gateway.core.context import current_request_context
from gateway.core.deadline import Deadline
from gateway.domain import ChatChunk, ChatRequest, ChatResult
from gateway.providers import CallTimeouts
from gateway.settings import DeadlineSettings, Settings
from tests.fakes import FakeClock, FakeProvider

URL = "/v1/chat/completions"
CHAT = {"model": "fast", "messages": [{"role": "user", "content": "hi"}]}


class DeadlineSpy(FakeProvider):
    """Records the deadline the context holds when the adapter is called, as an adapter
    deep in the call path would find it."""

    def __init__(self) -> None:
        super().__init__(name="mock")
        self.seen: list[Deadline | None] = []

    def _record(self) -> None:
        context = current_request_context()
        self.seen.append(None if context is None else context.deadline)

    async def complete(
        self, request: ChatRequest, *, model: str, timeouts: CallTimeouts | None = None
    ) -> ChatResult:
        self._record()
        return await super().complete(request, model=model, timeouts=timeouts)

    async def stream(
        self, request: ChatRequest, *, model: str, timeouts: CallTimeouts | None = None
    ) -> AsyncIterator[ChatChunk]:
        self._record()
        async for chunk in super().stream(request, model=model, timeouts=timeouts):
            yield chunk


@pytest.fixture
def settings() -> Settings:
    return Settings(_env_file=None, env="test", deadline=DeadlineSettings(default_s=45, max_s=120))


@pytest.fixture
def clock(app: FastAPI) -> Iterator[FakeClock]:
    clock = FakeClock(start=1_000)
    app.dependency_overrides[get_clock] = lambda: clock
    yield clock
    app.dependency_overrides.pop(get_clock, None)


@pytest.fixture
def spy(app: FastAPI) -> Iterator[DeadlineSpy]:
    provider = DeadlineSpy()
    app.dependency_overrides[get_providers] = lambda: {"mock": provider}
    yield provider
    app.dependency_overrides.pop(get_providers, None)


def only_deadline(spy: DeadlineSpy) -> Deadline:
    [deadline] = spy.seen
    assert deadline is not None
    return deadline


@pytest.mark.usefixtures("clock")
async def test_without_the_header_the_default_applies(
    client: httpx2.AsyncClient, spy: DeadlineSpy
) -> None:
    response = await client.post(URL, json=CHAT)
    assert response.status_code == 200
    deadline = only_deadline(spy)
    assert deadline.budget_s == 45
    assert deadline.expires_at == 1_045  # fixed on the app's clock


@pytest.mark.usefixtures("clock")
@pytest.mark.parametrize(("header", "budget"), [("20", 20), ("2.5", 2.5), ("600", 120)])
async def test_header_sets_the_budget_capped_at_the_max(
    client: httpx2.AsyncClient, spy: DeadlineSpy, header: str, budget: float
) -> None:
    response = await client.post(URL, json=CHAT, headers={"X-Request-Deadline": header})
    assert response.status_code == 200
    assert only_deadline(spy).budget_s == budget


@pytest.mark.usefixtures("clock")
async def test_the_streaming_path_sees_the_deadline_too(
    client: httpx2.AsyncClient, spy: DeadlineSpy
) -> None:
    response = await client.post(
        URL, json={**CHAT, "stream": True}, headers={"X-Request-Deadline": "10"}
    )
    assert response.status_code == 200
    assert only_deadline(spy).expires_at == 1_010


async def test_the_deadline_counts_down_on_the_injected_clock(
    client: httpx2.AsyncClient, spy: DeadlineSpy, clock: FakeClock
) -> None:
    await client.post(URL, json=CHAT, headers={"X-Request-Deadline": "10"})
    deadline = only_deadline(spy)
    clock.advance(4)
    assert deadline.remaining() == 6
    clock.advance(6)
    assert deadline.expired


@pytest.mark.parametrize("header", ["0", "-1", "soon", "nan", "1e3"])
async def test_a_bad_header_is_a_400_before_any_upstream_call(
    client: httpx2.AsyncClient, spy: DeadlineSpy, header: str
) -> None:
    response = await client.post(URL, json=CHAT, headers={"X-Request-Deadline": header})
    assert response.status_code == 400
    error = response.json()["error"]
    assert error["code"] == "invalid_deadline"
    assert error["type"] == "invalid_request_error"
    assert error["retryable"] is False
    assert response.headers["x-should-retry"] == "false"
    assert spy.calls == []


@pytest.fixture
def log_buffer(app: FastAPI) -> io.StringIO:
    # Swapped at setup: during the test body pytest adds its own capture handler.
    [handler] = logging.getLogger().handlers
    assert isinstance(handler, logging.StreamHandler)
    buffer = io.StringIO()
    handler.setStream(buffer)
    return buffer


@pytest.mark.usefixtures("spy")
async def test_the_access_log_reports_the_budget(
    client: httpx2.AsyncClient, log_buffer: io.StringIO
) -> None:
    await client.post(URL, json=CHAT, headers={"X-Request-Deadline": "15"})

    [access] = [
        line
        for line in map(json.loads, log_buffer.getvalue().splitlines())
        if line["logger"] == "gateway.access"
    ]
    assert access["deadline_s"] == 15


@pytest.mark.usefixtures("spy")
async def test_other_endpoints_ignore_the_header(client: httpx2.AsyncClient) -> None:
    response = await client.get("/v1/models", headers={"X-Request-Deadline": "nonsense"})
    assert response.status_code == 200
