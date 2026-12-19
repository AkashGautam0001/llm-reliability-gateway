"""Load shedding: a fast 503 ``overloaded`` when the gateway is at capacity.

An ASGI middleware around the whole app, so a request is admitted (or not) before any
work is done for it: no body read, no JSON parsed, no route run. It sits inside the
request-context middleware, so a shed request still gets a request id, an error
envelope and an access-log line (``error_code: overloaded``). Nothing else is logged
per shed request: under overload, the logs are the last thing that should grow.

An admitted request holds its slot until its response has been sent in full; for a
stream, until the stream ends or the client leaves. That is when its resources (a
connection, a bulkhead slot) are actually free.

Health checks are exempt: an orchestrator that sees a busy gateway fail its liveness
probe would restart it, turning overload into an outage. Readiness too: a busy gateway
failing it would be taken out of rotation, piling its load onto the others until they
fail it as well. Metrics too: they are how anyone sees the overload.
"""

from collections.abc import Collection

from starlette.types import ASGIApp, Receive, Scope, Send

from gateway.api.errors import error_response
from gateway.core.errors import OverloadedError
from gateway.resilience.admission import AdmissionLimiter

EXEMPT_PATHS: frozenset[str] = frozenset({"/healthz", "/readyz", "/metrics"})


class LoadSheddingMiddleware:
    def __init__(
        self,
        app: ASGIApp,
        limiter: AdmissionLimiter,
        *,
        retry_after_s: float,
        exempt_paths: Collection[str] = EXEMPT_PATHS,
    ) -> None:
        self.app = app
        self.limiter = limiter
        self.retry_after_s = retry_after_s
        self.exempt_paths = exempt_paths

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["path"] in self.exempt_paths:
            await self.app(scope, receive, send)
            return
        if not await self.limiter.try_acquire():
            error = OverloadedError(retry_after_s=self.retry_after_s)
            await error_response(error)(scope, receive, send)
            return
        try:
            await self.app(scope, receive, send)
        finally:
            self.limiter.release()
