"""Request context middleware: request ids and one access-log line per request."""

import time

import structlog
from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from gateway.core.context import request_id_var
from gateway.core.ids import is_valid_request_id, new_request_id
from gateway.core.logging import get_logger

REQUEST_ID_HEADER = "x-request-id"

access_log = get_logger("gateway.access")


class RequestContextMiddleware:
    """Give every request an id, put it in the logs and the response, and log the outcome.

    Written as plain ASGI rather than Starlette's BaseHTTPMiddleware: that one wraps
    streaming responses awkwardly and runs the app in a separate task, which breaks
    contextvars. We stream SSE later, so this middleware has to pass streams through.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        incoming = Headers(scope=scope).get(REQUEST_ID_HEADER)
        request_id = (
            incoming if incoming is not None and is_valid_request_id(incoming) else new_request_id()
        )

        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(request_id=request_id)
        token = request_id_var.set(request_id)

        status = 500  # what the client gets if the app raises before sending anything
        start = time.perf_counter()

        async def send_with_request_id(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                MutableHeaders(scope=message)[REQUEST_ID_HEADER] = request_id
            await send(message)

        try:
            await self.app(scope, receive, send_with_request_id)
        finally:
            latency_ms = round((time.perf_counter() - start) * 1000, 2)
            log = access_log.error if status >= 500 else access_log.info
            log(
                "request",
                method=scope["method"],
                path=scope["path"],
                status=status,
                latency_ms=latency_ms,
            )
            request_id_var.reset(token)
            structlog.contextvars.clear_contextvars()
