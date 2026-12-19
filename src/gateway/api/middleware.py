"""Request context middleware: request ids, one access-log line, the metrics and one
usage event per request."""

import structlog
from opentelemetry import trace
from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from gateway.api.errors import internal_error_response
from gateway.core.context import REQUEST_ID_HEADER, RequestContext, request_context_var
from gateway.core.ids import is_valid_request_id, new_request_id
from gateway.core.logging import get_logger
from gateway.telemetry.metrics import GatewayMetrics
from gateway.telemetry.tracing import describe_request
from gateway.usage import UsageEvent, UsageSink

access_log = get_logger("gateway.access")
error_log = get_logger("gateway.errors")

# The requests the metrics count. By path, not by route: a shed request, or one with a bad
# key, never reaches the route, and those are the ones an error rate must include.
CHAT_PATH = "/v1/chat/completions"


class RequestContextMiddleware:
    """Give every request an id, put it in the logs and the response, and log the outcome.

    Once the response is finished (a stream's last byte sent, its tokens and budget
    settled), it also counts the request in the app's ``metrics``, and hands the request's
    usage event to the app's ``usage_publisher``, which sends it in the background.

    It is also the last line of defence: an exception nothing else handled becomes a
    500 error envelope here, with the request id, and its traceback goes to the logs only.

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
        context = RequestContext(request_id=request_id)
        token = request_context_var.set(context)

        server_span = trace.get_current_span()  # a no-op one when tracing is off
        status = 500
        response_started = False

        async def send_with_request_id(message: Message) -> None:
            nonlocal status, response_started
            if message["type"] == "http.response.start":
                status = message["status"]
                response_started = True
                # Read the context now, as late as possible: whatever was recorded
                # before the response started is reported. (Once headers are sent, they
                # can't change: a streamed response reports the state at its first byte.)
                MutableHeaders(scope=message).update(context.response_headers())
            elif message["type"] == "http.response.body" and not message.get("more_body"):
                # Now: the server span ends as soon as this last message is sent.
                describe_request(server_span, context)
            await send(message)

        try:
            await self.app(scope, receive, send_with_request_id)
        except Exception:
            error_log.exception("unhandled_error")
            if response_started:
                # Part of the response is already on the wire (a stream broke midway):
                # no valid error response is possible, so let the server close the connection.
                raise
            await internal_error_response()(scope, receive, send_with_request_id)
        finally:
            describe_request(server_span, context)  # a client that left got no last message
            log = access_log.error if status >= 500 else access_log.info
            log(
                "request",
                method=scope["method"],
                path=scope["path"],
                status=status,
                latency_ms=context.elapsed_ms(),
                **context.log_fields(),
            )
            _count_request(scope, context, status)
            _publish_usage(scope, context, status)
            request_context_var.reset(token)
            structlog.contextvars.clear_contextvars()


def _count_request(scope: Scope, context: RequestContext, status: int) -> None:
    if scope["method"] != "POST" or scope["path"] != CHAT_PATH:
        return
    app = scope.get("app")
    metrics: GatewayMetrics | None = None if app is None else getattr(app.state, "metrics", None)
    if metrics is not None:
        metrics.observe_request(context, status=status)


def _publish_usage(scope: Scope, context: RequestContext, status: int) -> None:
    """Hand the request's usage event, if it has one, to the app's publisher (None when
    usage publishing is off). Synchronous and never raising: the send itself happens in
    the background, so this costs the request nothing."""
    app = scope.get("app")  # the Starlette app the request came in through
    sink: UsageSink | None = None if app is None else getattr(app.state, "usage_publisher", None)
    if sink is None:
        return
    event = UsageEvent.from_context(context, status=status)
    if event is not None:
        sink.publish(event)
