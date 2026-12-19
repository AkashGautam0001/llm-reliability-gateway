"""Running the app under Uvicorn, and stopping it without cutting anyone off.

On SIGTERM (what Docker and Kubernetes send to stop a container):

1. **Say so.** ``/readyz`` answers 503 ``draining`` at once. The gateway keeps serving for
   ``readiness_delay_s``: until the load balancer has noticed, it still sends requests
   here, and refusing them would be exactly the errors a rolling deploy must not cause.
2. **Stop accepting.** The listening socket and idle connections are closed. A new
   connection is refused, which a load balancer retries on another instance.
3. **Drain.** Requests in flight, streams included, get ``drain_timeout_s`` to finish.
   Whatever is left then is cancelled.
4. **Clean up.** The app's lifespan waits for the cancelled requests to settle their
   budgets, stops the background tasks and closes the clients (see ``gateway.main``).

Uvicorn does 2 and 3; this adds 1 and the time limits. The orchestrator must allow for
all of it before it sends SIGKILL: see the README.

Ctrl+C skips the delay, since nobody load-balances a developer's terminal. A second
Ctrl+C stops at once.
"""

import asyncio
import contextlib
import signal
import socket
from types import FrameType
from typing import Final

import uvicorn
from fastapi import FastAPI

from gateway.core.logging import get_logger
from gateway.settings import Settings

log = get_logger("gateway.shutdown")

_POLL_S: Final = 0.1


class GatewayServer(uvicorn.Server):
    def __init__(self, config: uvicorn.Config, app: FastAPI, *, readiness_delay_s: float) -> None:
        super().__init__(config)
        self._app = app
        self._readiness_delay_s = readiness_delay_s
        self._interrupted = False  # stopped from a terminal, with Ctrl+C

    def handle_exit(self, sig: int, frame: FrameType | None) -> None:
        # A signal handler: it may run between any two bytecodes, so it only sets flags.
        if sig == signal.SIGINT:
            self._interrupted = True
        super().handle_exit(sig, frame)

    async def shutdown(self, sockets: list[socket.socket] | None = None) -> None:
        self._app.state.draining = True  # /readyz fails from here on
        delay_s = 0.0 if self._interrupted else self._readiness_delay_s
        log.info(
            "shutdown_started",
            in_flight=self._app.state.admission.in_flight,
            readiness_delay_s=delay_s,
            drain_timeout_s=self.config.timeout_graceful_shutdown,
        )
        # In steps, so that a Ctrl+C meanwhile is noticed: the handler can only set a flag.
        loop = asyncio.get_running_loop()
        until = loop.time() + delay_s
        while (left := until - loop.time()) > 0 and not self.force_exit:  # noqa: ASYNC110
            await asyncio.sleep(min(left, _POLL_S))
        await super().shutdown(sockets)


def serve(app: FastAPI, settings: Settings) -> None:
    """Serve ``app`` until it is told to stop. Blocks."""
    config = uvicorn.Config(
        app,
        host=settings.server.host,
        port=settings.server.port,
        log_level=settings.log.level.lower(),
        log_config=None,  # logging is configured by create_app, not by uvicorn
        access_log=False,  # RequestContextMiddleware writes the access line
        timeout_graceful_shutdown=settings.shutdown.drain_timeout_s,
    )
    server = GatewayServer(config, app, readiness_delay_s=settings.shutdown.readiness_delay_s)
    # Uvicorn raises the signal again once it has shut down; for Ctrl+C, that is this.
    with contextlib.suppress(KeyboardInterrupt):
        server.run()
