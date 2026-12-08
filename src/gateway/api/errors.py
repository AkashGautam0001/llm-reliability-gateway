"""Turn every failure into the same JSON envelope: {"error": {type, code, message, ...}}."""

import structlog
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from gateway.core.context import get_request_id
from gateway.core.errors import (
    ConflictError,
    GatewayError,
    InternalError,
    InvalidRequestError,
    MethodNotAllowedError,
    NotFoundError,
    RateLimitedError,
    RequestTooLargeError,
)
from gateway.core.logging import get_logger

log = get_logger("gateway.errors")

# Framework-raised HTTP errors (unknown route, wrong method...) mapped onto our taxonomy.
_HTTP_STATUS_TO_ERROR: dict[int, type[GatewayError]] = {
    400: InvalidRequestError,
    404: NotFoundError,
    405: MethodNotAllowedError,
    409: ConflictError,
    413: RequestTooLargeError,
    429: RateLimitedError,
}


def error_response(error: GatewayError) -> JSONResponse:
    # Lets the access-log line say *why* a request failed, not just its status.
    structlog.contextvars.bind_contextvars(error_code=error.code)
    body = error.to_body(get_request_id())
    return JSONResponse(body.to_envelope(), status_code=error.status, headers=error.headers())


def internal_error_response() -> JSONResponse:
    return error_response(InternalError())


async def handle_gateway_error(_: Request, exc: GatewayError) -> JSONResponse:
    return error_response(exc)


async def handle_validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
    """400 naming the failing fields. Input values are never echoed back or logged:
    they may be prompts or secrets. (FastAPI's default 422 response includes them.)"""
    problems = [
        f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}" for error in exc.errors()
    ]
    return error_response(InvalidRequestError("Invalid request: " + "; ".join(problems)))


async def handle_http_exception(_: Request, exc: StarletteHTTPException) -> JSONResponse:
    error_class = _HTTP_STATUS_TO_ERROR.get(exc.status_code)
    if error_class is None:
        error_class = InternalError if exc.status_code >= 500 else InvalidRequestError
    response = error_response(error_class())
    if exc.headers:  # e.g. Allow on a 405
        response.headers.update(exc.headers)
    return response


def register_exception_handlers(app: FastAPI) -> None:
    """Unhandled exceptions are not handled here but in RequestContextMiddleware: Starlette
    runs its catch-all handler outside our middleware, where the request id is gone."""
    app.exception_handler(GatewayError)(handle_gateway_error)
    app.exception_handler(RequestValidationError)(handle_validation_error)
    app.exception_handler(StarletteHTTPException)(handle_http_exception)
