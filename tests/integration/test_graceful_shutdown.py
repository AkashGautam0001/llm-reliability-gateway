"""Stopping a real gateway process with a real signal while a stream is running."""

import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httpx2
import pytest

from tests.fakes import closed_port

ROOT = Path(__file__).parents[2]
URL = "/v1/chat/completions"
STREAM: dict[str, Any] = {
    "model": "fast",
    "messages": [{"role": "user", "content": "Tell me"}],
    "stream": True,
}
# The gateway as `python -m gateway` runs it, except that no key (so no database) is needed.
SERVE = """
from gateway.main import create_app
from gateway.server import serve
from gateway.settings import get_settings
from tests.conftest import skip_auth
serve(skip_auth(create_app(get_settings())), get_settings())
"""
# Windows can't send SIGTERM (os.kill there just kills). Ctrl+Break is its nearest
# equivalent: Uvicorn handles it, and so do we, in the same way.
WINDOWS = sys.platform == "win32"


class Gateway:
    def __init__(self, process: "subprocess.Popen[bytes]", url: str, log: Path) -> None:
        self.process = process
        self.url = url
        self.log = log

    def terminate(self) -> None:
        if sys.platform == "win32":
            self.process.send_signal(signal.CTRL_BREAK_EVENT)
        else:
            self.process.send_signal(signal.SIGTERM)

    def output(self) -> str:
        """Wait for it to exit, and return its logs."""
        self.process.wait(timeout=20)
        return self.log.read_text(encoding="utf-8")


StartGateway = Callable[..., Gateway]


@pytest.fixture
def start_gateway(live_url: str, tmp_path: Path) -> Iterator[StartGateway]:
    processes: list[subprocess.Popen[bytes]] = []
    # A file, not a pipe: a pipe nobody reads fills up, and the gateway would block on it.
    log = tmp_path / "gateway.log"

    def start(*, readiness_delay_s: float, drain_timeout_s: int) -> Gateway:
        port = closed_port()
        off = ("RATE_LIMIT", "BUDGETS", "CACHE", "USAGE", "IDEMPOTENCY")  # they need Redis
        env = {
            **{k: v for k, v in os.environ.items() if not k.startswith("GATEWAY_")},
            **{f"GATEWAY_{name}__ENABLED": "false" for name in off},
            "PYTHONPATH": str(ROOT),
            "PYTHONUNBUFFERED": "1",
            "GATEWAY_ENV": "test",
            "GATEWAY_SERVER__PORT": str(port),
            "GATEWAY_MOCK__BASE_URL": f"{live_url}/v1",
            "GATEWAY_READINESS__TIMEOUT_S": "0.2",  # there is no database to wait for
            "GATEWAY_SHUTDOWN__READINESS_DELAY_S": str(readiness_delay_s),
            "GATEWAY_SHUTDOWN__DRAIN_TIMEOUT_S": str(drain_timeout_s),
        }
        with log.open("wb") as output:
            process = subprocess.Popen(  # noqa: S603  # our own code, our own arguments
                [sys.executable, "-c", SERVE],
                cwd=ROOT,
                env=env,
                stdout=output,
                stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if WINDOWS else 0,
            )
        processes.append(process)
        gateway = Gateway(process, f"http://127.0.0.1:{port}", log)
        deadline = time.monotonic() + 30
        while True:
            try:
                httpx2.get(f"{gateway.url}/healthz")
                return gateway
            except httpx2.TransportError:
                assert process.poll() is None, log.read_text(encoding="utf-8")
                assert time.monotonic() < deadline, "the gateway did not start"
                time.sleep(0.1)

    yield start
    for process in processes:
        if process.poll() is None:
            process.kill()
            process.wait()


@pytest.fixture
def mock_admin(live_url: str) -> Iterator[httpx2.Client]:
    with httpx2.Client(base_url=live_url) as admin:
        yield admin
        admin.delete("/_mock/faults")


def refuses_connections(url: str) -> bool:
    try:
        httpx2.get(f"{url}/healthz")
    except httpx2.ConnectError:
        return True
    except httpx2.TransportError:
        return False  # caught at the very moment of closing: ask again
    return False


def wait_until(condition: Callable[[], bool], timeout_s: float = 10) -> None:
    deadline = time.monotonic() + timeout_s
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.05)


def test_a_stream_running_at_sigterm_completes(
    start_gateway: StartGateway, mock_admin: httpx2.Client
) -> None:
    gateway = start_gateway(readiness_delay_s=2.0, drain_timeout_s=20)
    mock_admin.put("/_mock/faults", json={"chunk_delay_ms": 700}).raise_for_status()

    with (
        httpx2.Client(base_url=gateway.url, timeout=20) as client,
        client.stream("POST", URL, json=STREAM) as response,
    ):
        lines = response.iter_lines()
        received = [next(lines)]
        gateway.terminate()

        # First: not ready, but requests that still arrive are served.
        with httpx2.Client(base_url=gateway.url) as probe:
            wait_until(lambda: probe.get("/readyz").json()["status"] == "draining")
            assert probe.get("/readyz").status_code == 503
            assert probe.get("/v1/models").status_code == 200
        # Then: no new connections, while the stream goes on.
        wait_until(lambda: refuses_connections(gateway.url))
        assert gateway.process.poll() is None
        received += lines

    assert [line for line in received if line][-1] == "data: [DONE]"
    logs = gateway.output()
    assert '"stream_outcome": "completed"' in logs
    assert "Application shutdown complete" in logs
    assert "Traceback" not in logs


def test_a_stream_still_running_after_the_drain_timeout_is_cut(
    start_gateway: StartGateway, mock_admin: httpx2.Client
) -> None:
    gateway = start_gateway(readiness_delay_s=0, drain_timeout_s=1)
    mock_admin.put("/_mock/faults", json={"chunk_delay_ms": 4000}).raise_for_status()

    received = ""
    with (
        httpx2.Client(base_url=gateway.url, timeout=20) as client,
        client.stream("POST", URL, json=STREAM) as response,
    ):
        started = time.monotonic()
        gateway.terminate()
        # The connection is closed on an unfinished body: the client can tell.
        with pytest.raises(httpx2.RemoteProtocolError):
            for text in response.iter_text():
                received += text
        assert time.monotonic() - started < 6

    assert "[DONE]" not in received
    logs = gateway.output()
    assert "timeout graceful shutdown exceeded" in logs
    assert "requests_abandoned" not in logs  # it was cancelled, and then settled
    assert '"event": "request"' in logs  # and it still has its access-log line
    assert "Application shutdown complete" in logs
