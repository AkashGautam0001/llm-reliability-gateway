"""The responses (and non-responses) for each failure mode."""

from collections.abc import AsyncIterator
from typing import assert_never

from fastapi import Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from mock_provider.faults import FailureMode, FaultPlan, openai_error_body

# A completion cut off mid-object: valid UTF-8, invalid JSON.
MALFORMED_BODY = b'{"id": "chatcmpl-mock-broken", "object": "chat.completion", "choices": [{"ind'


class InjectedConnectionReset(ConnectionResetError):
    """Raised mid-response so the server drops the connection."""


def status_response(plan: FaultPlan, headers: dict[str, str]) -> Response:
    if plan.retry_after_s is not None:
        headers = {**headers, "Retry-After": str(plan.retry_after_s)}
    return JSONResponse(
        status_code=plan.error_status,
        content=openai_error_body(plan.error_status, "Injected fault."),
        headers=headers,
    )


def malformed_response(headers: dict[str, str]) -> Response:
    return Response(MALFORMED_BODY, media_type="application/json", headers=headers)


def reset_response(headers: dict[str, str]) -> Response:
    """Send the status line, headers and a few body bytes, then fail.

    Once a response has started, the server can't send an error response any more, so
    it closes the connection. The client sees a 200 whose body never completes, the
    same thing it sees when a connection is reset during a real upstream call. (A reset
    before any bytes is not possible from inside an ASGI app.)
    """

    async def body() -> AsyncIterator[bytes]:
        yield MALFORMED_BODY[:20]
        raise InjectedConnectionReset("injected connection reset")

    return StreamingResponse(body(), media_type="application/json", headers=headers)


async def hang(request: Request) -> None:
    """Never answer. Return only when the client gives up and disconnects.

    Waiting for ``http.disconnect`` instead of sleeping forever means a hung request
    doesn't leave a task running after its client is gone.
    """
    while (await request.receive())["type"] != "http.disconnect":
        pass


async def failure_response(
    plan: FaultPlan, request: Request, headers: dict[str, str]
) -> Response | None:
    """The response for the planned failure, or None when the request should succeed."""
    match plan.failure:
        case None:
            return None
        case FailureMode.STATUS:
            return status_response(plan, headers)
        case FailureMode.MALFORMED:
            return malformed_response(headers)
        case FailureMode.RESET:
            return reset_response(headers)
        case FailureMode.HANG:
            await hang(request)
            return Response(status_code=499)  # nobody is listening any more
        case _:
            # mypy checks this is unreachable: add a FailureMode without a case above
            # and type checking fails here.
            assert_never(plan.failure)
