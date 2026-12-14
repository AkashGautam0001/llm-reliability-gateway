"""The public contract of ``stream=true``, black-box: the real OpenAI SDK, the gateway, and
the real mock provider on a socket (faults switched with its admin API).

The disconnect test also runs the *gateway* on a real socket: only there does a client
going away look like it does in production.
"""

import asyncio
import threading
import time
from collections.abc import Iterator
from typing import Any

import httpx2
import openai
import pytest
import uvicorn
from pydantic import AnyHttpUrl

from gateway.main import create_app
from gateway.settings import MockProviderSettings, Settings
from tests.conftest import skip_auth

URL = "/v1/chat/completions"
MESSAGES: list[Any] = [{"role": "user", "content": "Tell me a short story"}]


@pytest.fixture
def settings(live_url: str) -> Settings:
    return Settings(
        _env_file=None, env="test", mock=MockProviderSettings(base_url=AnyHttpUrl(f"{live_url}/v1"))
    )


@pytest.fixture
def mock_admin(live_url: str) -> Iterator[httpx2.Client]:
    with httpx2.Client(base_url=live_url) as admin:
        admin.delete("/_mock/faults")
        admin.delete("/_mock/stats")
        yield admin
        admin.delete("/_mock/faults")


@pytest.fixture
def sdk(client: httpx2.AsyncClient) -> openai.AsyncOpenAI:
    return openai.AsyncOpenAI(
        base_url="http://testserver/v1", api_key="gateway-key", http_client=client, max_retries=0
    )


async def test_sdk_reassembles_the_streamed_text(
    sdk: openai.AsyncOpenAI, mock_admin: httpx2.Client
) -> None:
    stream = await sdk.chat.completions.create(
        model="fast", messages=MESSAGES, stream=True, stream_options={"include_usage": True}
    )

    pieces = []
    finish_reasons = []
    usage = None
    async for chunk in stream:
        if chunk.choices:
            pieces.append(chunk.choices[0].delta.content or "")
            finish_reasons.append(chunk.choices[0].finish_reason)
        if chunk.usage is not None:
            usage = chunk.usage

    assert "".join(pieces).startswith("Mock reply to: Tell me a short story")
    assert len([p for p in pieces if p]) > 1
    assert finish_reasons[-1] == "stop"
    assert usage is not None
    assert usage.total_tokens == usage.prompt_tokens + usage.completion_tokens > 0


async def test_upstream_error_before_the_stream_is_an_sdk_error(
    sdk: openai.AsyncOpenAI, mock_admin: httpx2.Client
) -> None:
    mock_admin.put("/_mock/faults", json={"error_rate": 1.0, "error_status": 503})

    with pytest.raises(openai.APIStatusError) as exc_info:
        await sdk.chat.completions.create(model="fast", messages=MESSAGES, stream=True)

    assert exc_info.value.status_code == 502
    assert exc_info.value.code == "upstream_error"


async def test_upstream_cut_mid_stream_is_an_sdk_error(
    sdk: openai.AsyncOpenAI, mock_admin: httpx2.Client
) -> None:
    mock_admin.put("/_mock/faults", json={"cut_after_chunks": 3})
    stream = await sdk.chat.completions.create(model="fast", messages=MESSAGES, stream=True)
    received = []

    with pytest.raises(openai.APIError, match="The upstream provider failed"):
        async for chunk in stream:
            received.append(chunk)

    assert received  # the first chunks arrived before the cut


# --- the gateway on a real socket -----------------------------------------------------------


@pytest.fixture
def gateway_url(settings: Settings) -> Iterator[str]:
    server = uvicorn.Server(
        uvicorn.Config(skip_auth(create_app(settings)), host="127.0.0.1", port=0, log_config=None)
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        assert time.monotonic() < deadline, "gateway did not start"
        time.sleep(0.01)
    yield f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}"
    server.should_exit = True
    thread.join(timeout=10)


def mock_stats(admin: httpx2.Client) -> dict[str, int]:
    stats: dict[str, int] = admin.get("/_mock/stats").json()
    return stats


async def test_client_disconnect_stops_the_upstream_stream(
    gateway_url: str, mock_admin: httpx2.Client
) -> None:
    """A client that walks away must not leave the gateway reading (and paying for) the
    rest of the answer: the gateway closes its upstream stream too."""
    mock_admin.put("/_mock/faults", json={"chunk_delay_ms": 200})
    body = {"model": "fast", "messages": MESSAGES, "stream": True}

    async with (
        httpx2.AsyncClient(base_url=gateway_url, timeout=5) as client,
        client.stream("POST", URL, json=body) as response,
    ):
        assert response.status_code == 200
        async for line in response.aiter_lines():
            if line.startswith("data: "):
                break  # one event, then leave: closes the connection

    deadline = time.monotonic() + 5
    while mock_stats(mock_admin)["cancelled"] != 1:
        assert time.monotonic() < deadline, mock_stats(mock_admin)
        await asyncio.sleep(0.05)
    assert mock_stats(mock_admin)["completed"] == 0


async def test_client_disconnect_before_the_first_token_stops_the_upstream_stream(
    gateway_url: str, mock_admin: httpx2.Client
) -> None:
    """The slow-first-token case: the client gives up before the gateway has answered at
    all. The gateway must not keep waiting for (and paying for) an answer nobody reads."""
    mock_admin.put("/_mock/faults", json={"ttft_ms": 5000})
    body = {"model": "fast", "messages": MESSAGES, "stream": True}

    async with httpx2.AsyncClient(base_url=gateway_url, timeout=5) as client:
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0.5):  # give up while the mock is "thinking"
                await client.post(URL, json=body)
    start = time.monotonic()

    while mock_stats(mock_admin)["cancelled"] != 1:
        assert time.monotonic() - start < 3, mock_stats(mock_admin)  # well before 5 s
        await asyncio.sleep(0.05)
    assert mock_stats(mock_admin)["completed"] == 0


async def test_events_arrive_as_they_are_produced(
    gateway_url: str, mock_admin: httpx2.Client
) -> None:
    """No buffering on the way: the first event arrives long before the last."""
    mock_admin.put("/_mock/faults", json={"chunk_delay_ms": 100})
    body = {"model": "fast", "messages": MESSAGES, "stream": True}
    arrivals = []

    async with (
        httpx2.AsyncClient(base_url=gateway_url, timeout=10) as client,
        client.stream("POST", URL, json=body) as response,
    ):
        start = time.monotonic()
        async for line in response.aiter_lines():
            if line.startswith("data: "):
                arrivals.append(time.monotonic() - start)

    assert len(arrivals) > 3
    assert arrivals[-1] - arrivals[0] > 0.2  # spread out, not delivered in one burst
