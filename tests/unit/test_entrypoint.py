import signal
from typing import Any

import pytest
import uvicorn
from fastapi import FastAPI

from gateway import server
from gateway.__main__ import main
from gateway.main import create_app
from gateway.server import GatewayServer
from gateway.settings import Settings


def test_main_serves_the_app_with_the_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    servers: list[GatewayServer] = []
    monkeypatch.setattr(GatewayServer, "run", lambda self: servers.append(self))
    monkeypatch.setenv("GATEWAY_SERVER__HOST", "127.0.0.2")
    monkeypatch.setenv("GATEWAY_SERVER__PORT", "9123")
    monkeypatch.setenv("GATEWAY_LOG__LEVEL", "WARNING")
    monkeypatch.setenv("GATEWAY_SHUTDOWN__DRAIN_TIMEOUT_S", "7")

    main()

    [served] = servers
    config = served.config
    assert isinstance(config.app, FastAPI)
    assert (config.host, config.port, config.log_level) == ("127.0.0.2", 9123, "warning")
    assert config.log_config is None
    assert config.access_log is False
    assert config.timeout_graceful_shutdown == 7


async def shut_down(
    app: FastAPI, monkeypatch: pytest.MonkeyPatch, *signals: int, delay_s: float
) -> list[float]:
    """Deliver ``signals``, shut down, and return how long Uvicorn's own shutdown was put
    off, measured by the sleeps before it."""
    slept: list[float] = []
    now = 0.0

    class Loop:
        def time(self) -> float:
            return now

    async def sleep(seconds: float) -> None:
        nonlocal now
        assert app.state.draining is True  # not ready from before the first wait
        now += seconds
        slept.append(seconds)

    async def uvicorn_shutdown(self: Any, sockets: Any = None) -> None:
        pass

    monkeypatch.setattr(server.asyncio, "get_running_loop", Loop)
    monkeypatch.setattr(server.asyncio, "sleep", sleep)
    monkeypatch.setattr(uvicorn.Server, "shutdown", uvicorn_shutdown)
    running = GatewayServer(uvicorn.Config(app), app, readiness_delay_s=delay_s)
    for sig in signals:
        running.handle_exit(sig, None)
    assert running.should_exit
    await running.shutdown()
    return slept


@pytest.mark.parametrize(
    ("signals", "waited_s"),
    [
        ((signal.SIGTERM,), 2.0),
        ((signal.SIGINT,), 0.0),  # Ctrl+C: no load balancer to wait for
        ((signal.SIGTERM, signal.SIGINT), 0.0),  # an impatient operator
    ],
)
async def test_only_sigterm_waits_for_the_load_balancer(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, signals: tuple[int, ...], waited_s: float
) -> None:
    app = create_app(settings)
    assert app.state.draining is False

    slept = await shut_down(app, monkeypatch, *signals, delay_s=2.0)

    assert sum(slept) == pytest.approx(waited_s)
    assert app.state.draining is True
