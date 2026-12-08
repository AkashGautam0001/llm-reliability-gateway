"""Protocol-level faults, seen the way a real HTTP client sees them.

Most tests here run against a real Uvicorn server on a free port: over the in-process
ASGI transport a reset is just a Python exception and client timeouts don't apply.
"""

import contextlib
import json
import random
import threading
import time
from collections.abc import AsyncIterator, Iterator
from typing import Any

import httpx2
import pytest
import uvicorn
from fastapi import FastAPI

from mock_provider.app import create_app
from mock_provider.failures import InjectedConnectionReset
from mock_provider.faults import FailureMode, FaultConfig, recovered

BODY = {"model": "mock-small", "messages": [{"role": "user", "content": "hi"}]}


@pytest.fixture(scope="module")
def live_url() -> Iterator[str]:
    """The mock served by a real Uvicorn in a background thread, on a free port."""
    config = uvicorn.Config(create_app(), host="127.0.0.1", port=0, log_config=None, lifespan="off")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        assert time.monotonic() < deadline, "mock server did not start"
        time.sleep(0.01)
    port = server.servers[0].sockets[0].getsockname()[1]
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    thread.join(timeout=10)


@pytest.fixture
async def live(live_url: str) -> AsyncIterator[httpx2.AsyncClient]:
    async with httpx2.AsyncClient(base_url=live_url, timeout=5) as client:
        yield client


async def chat(client: httpx2.AsyncClient, **headers: str) -> httpx2.Response:
    return await client.post("/v1/chat/completions", json=BODY, headers=headers)


# --- one test per fault, over real HTTP ---------------------------------------------


async def test_rate_limit_with_retry_after(live: httpx2.AsyncClient) -> None:
    response = await chat(live, **{"X-Mock-Status": "429", "X-Mock-Retry-After": "7"})

    assert response.status_code == 429
    assert response.headers["retry-after"] == "7"
    assert response.json()["error"]["type"] == "rate_limit_error"


async def test_malformed_body_is_200_but_not_json(live: httpx2.AsyncClient) -> None:
    response = await chat(live, **{"X-Mock-Failure": "malformed"})

    assert response.status_code == 200
    assert response.headers["content-type"] == "application/json"
    assert response.headers["x-mock-fault"] == "malformed"
    with pytest.raises(json.JSONDecodeError):
        response.json()


async def test_reset_breaks_the_response_midway(live: httpx2.AsyncClient) -> None:
    """The client gets a status line, then the connection dies: a protocol error, not a status."""
    with pytest.raises(httpx2.RemoteProtocolError):
        await chat(live, **{"X-Mock-Failure": "reset"})


async def test_hang_never_answers_so_the_client_times_out(live: httpx2.AsyncClient) -> None:
    start = time.perf_counter()
    with pytest.raises(httpx2.ReadTimeout):
        await live.post(
            "/v1/chat/completions",
            json=BODY,
            headers={"X-Mock-Failure": "hang"},
            timeout=httpx2.Timeout(5, read=0.3),
        )

    assert 0.3 <= time.perf_counter() - start < 2


async def test_server_still_healthy_after_faults(live: httpx2.AsyncClient) -> None:
    for failure in ("reset", "malformed"):
        with contextlib.suppress(httpx2.RemoteProtocolError):
            await chat(live, **{"X-Mock-Failure": failure})

    assert (await chat(live)).status_code == 200


# --- in-process: recovery, defaults and the edges ------------------------------------


class FakeMonotonic:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def monotonic() -> FakeMonotonic:
    return FakeMonotonic()


@pytest.fixture
def mock_app(monotonic: FakeMonotonic) -> FastAPI:
    return create_app(rng=random.Random(42), monotonic=monotonic)


@pytest.fixture
async def mock_client(mock_app: FastAPI) -> AsyncIterator[httpx2.AsyncClient]:
    transport = httpx2.ASGITransport(app=mock_app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://mock") as client:
        yield client


async def test_recovers_after_n_seconds(
    mock_client: httpx2.AsyncClient, monotonic: FakeMonotonic
) -> None:
    await mock_client.put(
        "/_mock/faults", json={"error_rate": 1.0, "error_status": 503, "recover_after_s": 30}
    )

    assert (await chat(mock_client)).status_code == 503
    monotonic.now += 29.9
    assert (await chat(mock_client)).status_code == 503
    monotonic.now += 0.1
    assert (await chat(mock_client)).status_code == 200


async def test_setting_faults_again_restarts_the_recovery_clock(
    mock_client: httpx2.AsyncClient, monotonic: FakeMonotonic
) -> None:
    outage: dict[str, Any] = {"error_rate": 1.0, "recover_after_s": 10}
    await mock_client.put("/_mock/faults", json=outage)
    monotonic.now += 9
    await mock_client.put("/_mock/faults", json=outage)
    monotonic.now += 9

    assert (await chat(mock_client)).status_code == 500


async def test_recovery_cannot_be_set_by_header(mock_client: httpx2.AsyncClient) -> None:
    response = await chat(mock_client, **{"X-Mock-Recover-After-S": "1", "X-Mock-Status": "503"})

    assert response.status_code == 503  # unknown X-Mock-* headers are ignored


async def test_failure_mode_from_defaults(mock_client: httpx2.AsyncClient) -> None:
    await mock_client.put("/_mock/faults", json={"error_rate": 1.0, "failure": "malformed"})

    response = await chat(mock_client)

    assert response.status_code == 200
    assert response.headers["x-mock-fault"] == "malformed"


async def test_reset_in_process_surfaces_as_the_exception(
    mock_client: httpx2.AsyncClient,
) -> None:
    with pytest.raises(InjectedConnectionReset):
        await chat(mock_client, **{"X-Mock-Failure": "reset"})


async def test_hang_ends_when_the_client_disconnects(mock_app: FastAPI) -> None:
    """Calls the ASGI app directly so the test controls the disconnect."""
    messages: list[dict[str, Any]] = [
        {"type": "http.request", "body": json.dumps(BODY).encode(), "more_body": False},
        {"type": "http.request", "body": b"", "more_body": False},  # ignored while hanging
        {"type": "http.disconnect"},
    ]
    sent: list[dict[str, Any]] = []

    async def receive() -> dict[str, Any]:
        return messages.pop(0)

    async def send(message: dict[str, Any]) -> None:
        sent.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/chat/completions",
        "raw_path": b"/v1/chat/completions",
        "query_string": b"",
        "root_path": "",
        "headers": [(b"content-type", b"application/json"), (b"x-mock-failure", b"hang")],
        "client": ("127.0.0.1", 1),
        "server": ("mock", 80),
    }
    await mock_app(scope, receive, send)  # returns instead of hanging forever

    assert messages == []
    assert sent[0]["status"] == 499


@pytest.mark.parametrize("failure", list(FailureMode))
async def test_every_failure_mode_is_accepted_as_a_header(failure: FailureMode) -> None:
    config = FaultConfig.model_validate({"failure": failure.value})

    assert config.failure is failure


async def test_retry_after_only_when_set(mock_client: httpx2.AsyncClient) -> None:
    response = await chat(mock_client, **{"X-Mock-Status": "429"})

    assert response.status_code == 429
    assert "retry-after" not in response.headers


def test_recovered() -> None:
    assert not recovered(FaultConfig(), set_at=0, now=1e9)
    assert not recovered(FaultConfig(recover_after_s=5), set_at=10, now=14.9)
    assert recovered(FaultConfig(recover_after_s=5), set_at=10, now=15)
