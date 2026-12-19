"""Shared fixtures. Every test gets a clean environment and its own app."""

import os
import threading
import time
import uuid
from collections.abc import AsyncIterator, Iterator
from contextlib import contextmanager

import httpx2
import pytest
import uvicorn
from fastapi import FastAPI

from gateway.api.dependencies import authenticate
from gateway.auth.principal import ALL_ALIASES, Principal, Scopes
from gateway.main import create_app
from gateway.settings import Settings, get_settings
from mock_provider.app import create_app as create_mock_app

# pytester: runs a separate pytest session in a temp dir, to test our --live option.
pytest_plugins = ["pytester"]

# --- opt-in tests: real provider APIs, and the chaos suite ------------------------------------


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--live",
        action="store_true",
        default=False,
        help="also run `live` tests, which call real provider APIs (needs keys, costs money)",
    )
    parser.addoption(
        "--chaos",
        action="store_true",
        default=False,
        help="also run `chaos` tests, which break a whole compose stack (needs Docker, minutes)",
    )
    parser.addoption(
        "--chaos-results",
        default="chaos-results.json",
        metavar="PATH",
        help="where the chaos suite writes what it measured",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip `live` tests without --live, so CI never needs secrets, and `chaos` tests
    without --chaos, so a plain `pytest` never builds and breaks a stack."""
    for marker, why in (
        ("live", "calls a real provider API: run with --live"),
        ("chaos", "breaks a whole compose stack: run with --chaos"),
    ):
        if config.getoption(f"--{marker}"):
            continue
        skip = pytest.mark.skip(reason=why)
        for item in items:
            if item.get_closest_marker(marker) is not None:
                item.add_marker(skip)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Keep the developer's shell out of tests and reset the settings cache around each one."""
    for name in list(os.environ):
        if name.startswith("GATEWAY_"):
            monkeypatch.delenv(name)
    # Rate limiting is off unless a test turns it on (tests/redis/ do). It needs Redis,
    # and buckets shared between tests, or kept across runs in a developer's own Redis,
    # would make tests depend on each other.
    monkeypatch.setenv("GATEWAY_RATE_LIMIT__ENABLED", "false")
    # The response cache likewise: answers kept between tests would hide upstream calls.
    monkeypatch.setenv("GATEWAY_CACHE__ENABLED", "false")
    # And usage events: with no Redis, each request would leave a send behind it that
    # waits out a connection timeout.
    monkeypatch.setenv("GATEWAY_USAGE__ENABLED", "false")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def settings() -> Settings:
    """Test settings. Override by redefining this fixture in a test module or a conftest."""
    return Settings(_env_file=None, env="test")


# The caller every test is "authenticated" as, unless it tests authentication itself.
TEST_PRINCIPAL = Principal(
    tenant_id=uuid.UUID(int=1),
    tenant_name="test-tenant",
    key_id=uuid.UUID(int=2),
    key_prefix="000000000000",
    scopes=Scopes(aliases=frozenset({ALL_ALIASES})),
)


def skip_auth(app: FastAPI) -> FastAPI:
    """Serve ``app`` as if every request carried a valid key for ``TEST_PRINCIPAL``.

    For tests about something else, so they need no database and no key. Authentication
    has its own tests (tests/api/test_auth.py), which build the app without this.
    """
    app.dependency_overrides[authenticate] = lambda: TEST_PRINCIPAL
    return app


@pytest.fixture
def app(settings: Settings) -> FastAPI:
    return skip_auth(create_app(settings))


@pytest.fixture
async def client(app: FastAPI) -> AsyncIterator[httpx2.AsyncClient]:
    """An async HTTP client that calls the app in-process, with startup and shutdown run.

    ASGITransport sends requests straight to the app, with no network or port.
    It doesn't run the lifespan, so we enter it ourselves around the client.
    """
    transport = httpx2.ASGITransport(app=app)
    async with (
        app.router.lifespan_context(app),
        httpx2.AsyncClient(transport=transport, base_url="http://testserver") as client,
    ):
        yield client


@contextmanager
def serve_mock() -> Iterator[str]:
    """Run a mock provider on a real Uvicorn in a background thread, on a free port."""
    config = uvicorn.Config(
        create_mock_app(), host="127.0.0.1", port=0, log_config=None, lifespan="off"
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        assert time.monotonic() < deadline, "mock server did not start"
        time.sleep(0.01)
    port = server.servers[0].sockets[0].getsockname()[1]
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=10)


@pytest.fixture(scope="module")
def live_url() -> Iterator[str]:
    """The mock served on a real socket.

    Needed whenever a test depends on real network behaviour: in-process (ASGITransport)
    the whole body is collected before the client sees it, a dropped connection is just a
    Python exception, and client timeouts are not enforced.
    """
    with serve_mock() as url:
        yield url


@pytest.fixture(scope="module")
def backup_live_url() -> Iterator[str]:
    """A second, independent mock: a fallback provider whose faults are set separately."""
    with serve_mock() as url:
        yield url
