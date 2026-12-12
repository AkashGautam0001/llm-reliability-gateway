"""Layered timeouts against the real mock provider on a socket: each of its slow faults
(hang, slow first token, chunk delay) must end in the matching timeout, fast.

The routing config here gives the candidate short limits, so the tests take well
under a second each while the mock would stall for many.
"""

import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx2
import pytest
from pydantic import AnyHttpUrl

from gateway.settings import MockProviderSettings, Settings

URL = "/v1/chat/completions"
CHAT: dict[str, Any] = {"model": "fast", "messages": [{"role": "user", "content": "Tell me"}]}
STREAM = {**CHAT, "stream": True}
HANG = {"failure": "hang", "error_rate": 1.0}

TTFT_S = 1.0
IDLE_S = 0.3
TOTAL_S = 1.0
# How late a timeout may fire and still count as "on time": scheduling, a local HTTP
# round trip, and the Windows timer tick (see python-concepts.md).
SLACK_S = 0.5

ROUTING = f"""
version: 1
aliases:
  fast:
    candidates:
      - provider: mock
        model: mock-small
        timeouts: {{ connect_s: 0.4, ttft_s: {TTFT_S}, idle_s: {IDLE_S}, total_s: {TOTAL_S} }}
retry:
  max_attempts: 1   # one attempt: these tests time a single attempt's layers
models:
  mock:
    mock-small: {{ capabilities: [streaming], context_window: 16000 }}
"""


@pytest.fixture
def settings(live_url: str, tmp_path: Path) -> Settings:
    routing = tmp_path / "routing.yaml"
    routing.write_text(ROUTING, encoding="utf-8")
    return Settings(
        _env_file=None,
        env="test",
        routing_config=routing,
        mock=MockProviderSettings(base_url=AnyHttpUrl(f"{live_url}/v1")),
    )


@pytest.fixture
def mock_admin(live_url: str) -> Iterator[httpx2.Client]:
    with httpx2.Client(base_url=live_url) as admin:
        admin.delete("/_mock/faults")
        admin.delete("/_mock/stats")
        yield admin
        admin.delete("/_mock/faults")


def assert_upstream_timeout(response: httpx2.Response) -> None:
    assert response.status_code == 504, response.text
    error = response.json()["error"]
    assert error["code"] == "upstream_timeout"
    assert error["retryable"] is True


async def timed_post(
    client: httpx2.AsyncClient, body: dict[str, Any], **kwargs: Any
) -> tuple[httpx2.Response, float]:
    start = time.monotonic()
    response = await client.post(URL, json=body, **kwargs)
    return response, time.monotonic() - start


async def test_a_hung_provider_hits_the_total_timeout(
    client: httpx2.AsyncClient, mock_admin: httpx2.Client
) -> None:
    mock_admin.put("/_mock/faults", json=HANG)
    response, elapsed = await timed_post(client, CHAT)
    assert_upstream_timeout(response)
    assert TOTAL_S - 0.05 <= elapsed < TOTAL_S + SLACK_S


async def test_a_hung_provider_hits_the_first_token_timeout_when_streaming(
    client: httpx2.AsyncClient, mock_admin: httpx2.Client
) -> None:
    mock_admin.put("/_mock/faults", json=HANG)
    response, elapsed = await timed_post(client, STREAM)
    assert_upstream_timeout(response)  # before the first byte: still a proper status
    assert TTFT_S - 0.05 <= elapsed < TTFT_S + SLACK_S


async def test_a_slow_first_token_hits_the_first_token_timeout(
    client: httpx2.AsyncClient, mock_admin: httpx2.Client
) -> None:
    mock_admin.put("/_mock/faults", json={"ttft_ms": 5000})
    response, elapsed = await timed_post(client, STREAM)
    assert_upstream_timeout(response)
    assert elapsed < TTFT_S + SLACK_S  # not the 5 s the mock wanted
    stats = mock_admin.get("/_mock/stats").json()
    assert stats["completed"] == 0


async def test_a_chunk_delay_hits_the_idle_timeout_mid_stream(
    client: httpx2.AsyncClient, mock_admin: httpx2.Client
) -> None:
    # The mock's first event only carries the role, which the adapter drops, so the
    # first *token* already waits one chunk delay. 0.6 s fits the first-token limit
    # (1.0 s) but not the idle gap (0.3 s): the stream starts, then stalls.
    mock_admin.put("/_mock/faults", json={"chunk_delay_ms": 600})
    start = time.monotonic()
    async with client.stream("POST", URL, json=STREAM) as response:
        assert response.status_code == 200  # the first chunk came at once
        events = [line async for line in response.aiter_lines() if line.startswith("data: ")]
    elapsed = time.monotonic() - start

    assert len(events) >= 2
    assert '"content"' in events[0]  # the stream started
    assert '"upstream_timeout"' in events[-1]  # then the stall became an error event
    assert "data: [DONE]" not in events  # never mistaken for a complete answer
    assert elapsed < 0.6 + IDLE_S + SLACK_S  # not the whole answer at 0.6 s a chunk


async def test_a_stream_that_keeps_flowing_may_outlast_total(
    client: httpx2.AsyncClient, mock_admin: httpx2.Client
) -> None:
    """Gaps under the idle limit, the whole stream longer than total_s: a success."""
    mock_admin.put("/_mock/faults", json={"chunk_delay_ms": 150})
    words = "one two three four five six seven eight nine ten"
    body = {**STREAM, "messages": [{"role": "user", "content": words}]}
    start = time.monotonic()
    async with client.stream("POST", URL, json=body) as response:
        assert response.status_code == 200
        events = [line async for line in response.aiter_lines() if line.startswith("data: ")]
    assert events[-1] == "data: [DONE]"
    assert time.monotonic() - start > TOTAL_S


async def test_the_request_deadline_wins_over_a_longer_timeout(
    client: httpx2.AsyncClient, mock_admin: httpx2.Client
) -> None:
    mock_admin.put("/_mock/faults", json=HANG)
    response, elapsed = await timed_post(client, CHAT, headers={"X-Request-Deadline": "0.2"})
    assert_upstream_timeout(response)
    assert elapsed < 0.2 + SLACK_S
    assert elapsed < TOTAL_S  # the candidate's own 0.8 s never came into play


async def test_a_healthy_provider_is_unaffected(
    client: httpx2.AsyncClient, mock_admin: httpx2.Client
) -> None:
    response = await client.post(URL, json=CHAT)
    assert response.status_code == 200
    async with client.stream("POST", URL, json=STREAM) as streamed:
        events = [line async for line in streamed.aiter_lines() if line.startswith("data: ")]
    assert events[-1] == "data: [DONE]"
