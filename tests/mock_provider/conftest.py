"""Fixtures for the mock provider's own tests."""

import threading
import time
from collections.abc import Iterator

import pytest
import uvicorn

from mock_provider.app import create_app


@pytest.fixture(scope="module")
def live_url() -> Iterator[str]:
    """The mock served by a real Uvicorn in a background thread, on a free port.

    Needed whenever a test depends on real network behaviour: in-process (ASGITransport)
    the whole body is collected before the client sees it, a dropped connection is just a
    Python exception, and client timeouts are not enforced.
    """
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
