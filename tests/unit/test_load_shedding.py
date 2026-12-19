"""The load-shedding middleware around tiny ASGI apps: what it admits, refuses and frees."""

import asyncio
import json

import pytest
from starlette.types import Message, Receive, Scope, Send

from gateway.api.overload import LoadSheddingMiddleware
from gateway.resilience.admission import AdmissionLimiter


def http_scope(path: str = "/v1/chat/completions") -> Scope:
    return {"type": "http", "method": "POST", "path": path, "headers": []}


async def no_body() -> Message:
    return {"type": "http.request", "body": b"", "more_body": False}


class Sent:
    def __init__(self) -> None:
        self.messages: list[Message] = []

    async def __call__(self, message: Message) -> None:
        self.messages.append(message)

    @property
    def status(self) -> int:
        return int(self.messages[0]["status"])

    @property
    def headers(self) -> dict[str, str]:
        return {k.decode(): v.decode() for k, v in self.messages[0]["headers"]}

    @property
    def body(self) -> dict[str, object]:
        return dict(json.loads(self.messages[1]["body"]))


async def ok_app(scope: Scope, receive: Receive, send: Send) -> None:
    await send({"type": "http.response.start", "status": 200, "headers": []})
    await send({"type": "http.response.body", "body": b"ok"})


def shedding(app: object = ok_app, limit: int = 1) -> LoadSheddingMiddleware:
    limiter = AdmissionLimiter(limit, max_queue=0, max_wait_s=0)
    return LoadSheddingMiddleware(app, limiter, retry_after_s=2)  # type: ignore[arg-type]


async def test_an_admitted_request_runs_and_frees_its_slot() -> None:
    middleware = shedding()
    sent = Sent()

    await middleware(http_scope(), no_body, sent)

    assert sent.status == 200
    assert middleware.limiter.in_flight == 0


async def test_at_capacity_a_request_gets_503_overloaded_with_retry_after() -> None:
    middleware = shedding()
    await middleware.limiter.try_acquire()  # the one slot is taken
    sent = Sent()

    await middleware(http_scope(), no_body, sent)

    assert sent.status == 503
    assert sent.headers["retry-after"] == "2"
    assert sent.body["error"] == {
        "message": "The gateway is overloaded. Retry later.",
        "type": "api_error",
        "code": "overloaded",
        "request_id": None,
        "retryable": True,
    }
    assert middleware.limiter.in_flight == 1  # the refused request took nothing


@pytest.mark.parametrize("path", ["/healthz", "/readyz", "/metrics"])
async def test_health_checks_and_metrics_are_never_shed(path: str) -> None:
    middleware = shedding()
    await middleware.limiter.try_acquire()
    sent = Sent()

    await middleware(http_scope(path), no_body, sent)

    assert sent.status == 200


async def test_non_http_scopes_pass_through() -> None:
    seen: list[str] = []

    async def lifespan_app(scope: Scope, receive: Receive, send: Send) -> None:
        seen.append(scope["type"])

    middleware = shedding(lifespan_app)
    await middleware.limiter.try_acquire()

    await middleware({"type": "lifespan"}, no_body, Sent())

    assert seen == ["lifespan"]


async def test_a_failing_request_still_frees_its_slot() -> None:
    async def broken(scope: Scope, receive: Receive, send: Send) -> None:
        raise RuntimeError("boom")

    middleware = shedding(broken)

    with pytest.raises(RuntimeError):
        await middleware(http_scope(), no_body, Sent())
    assert middleware.limiter.in_flight == 0


async def test_a_stream_holds_its_slot_until_it_ends() -> None:
    more = asyncio.Event()

    async def streaming(scope: Scope, receive: Receive, send: Send) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"data: 1\n\n", "more_body": True})
        await more.wait()
        await send({"type": "http.response.body", "body": b"data: [DONE]\n\n"})

    middleware = shedding(streaming)
    sent = Sent()
    running = asyncio.create_task(middleware(http_scope(), no_body, sent))
    await asyncio.sleep(0.01)

    assert sent.status == 200  # headers are out...
    assert middleware.limiter.in_flight == 1  # ...but the stream still holds the slot
    more.set()
    await running
    assert middleware.limiter.in_flight == 0
