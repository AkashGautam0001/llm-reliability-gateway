"""Turn every failure into the same JSON envelope: {"error": {type, code, message, ...}}."""

from typing import assert_never

import structlog
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from gateway.core.context import current_request_context, get_request_id
from gateway.core.errors import (
    ConflictError,
    ContentPolicyError,
    GatewayError,
    InternalError,
    InvalidRequestError,
    MethodNotAllowedError,
    NotFoundError,
    RateLimitedError,
    RequestTooLargeError,
    UpstreamError,
    UpstreamRateLimitedError,
    UpstreamTimeoutError,
)
from gateway.core.logging import get_logger
from gateway.domain import ErrorCategory, ProviderError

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
    # And the usage record, through the request's context.
    if (context := current_request_context()) is not None:
        context.record_error(error.code)
    body = error.to_body(get_request_id())
    return JSONResponse(body.to_envelope(), status_code=error.status, headers=error.headers())


def internal_error_response() -> JSONResponse:
    return error_response(InternalError())


async def handle_gateway_error(_: Request, exc: GatewayError) -> JSONResponse:
    return error_response(exc)


def _is_json(content_type: str | None) -> bool:
    media_type = (content_type or "").split(";")[0].strip().lower()
    return media_type == "application/json" or media_type.endswith("+json")


async def handle_validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    """400 naming the failing fields. Input values are never echoed back or logged:
    they may be prompts or secrets. (FastAPI's default 422 response includes them.)"""
    errors = exc.errors()
    if any(error["type"] == "json_invalid" for error in errors):
        return error_response(InvalidRequestError("The request body is not valid JSON."))
    whole_body = [error for error in errors if tuple(error["loc"]) == ("body",)]
    if whole_body:
        # The body as a whole is unusable. Pydantic's messages ("Input should be a valid
        # dictionary or object to extract fields from") would only confuse a client.
        if not _is_json(request.headers.get("content-type")):
            # FastAPI parses only JSON it was told is JSON; anything else arrives as bytes.
            message = "The request body must be JSON, sent with Content-Type: application/json."
        elif whole_body[0]["type"] == "missing":
            message = "The request body is empty."
        else:
            message = "The request body must be a JSON object."
        return error_response(InvalidRequestError(message))
    problems = [
        f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}" for error in errors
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


def gateway_error_for(error: ProviderError) -> GatewayError:
    """The error the client sees for a provider failure.

    The provider's own message is never passed on: it can name upstream models, accounts
    or internals. It goes to the logs (see ``handle_provider_error``).
    """
    match error.category:
        case ErrorCategory.TIMEOUT:
            return UpstreamTimeoutError()
        case ErrorCategory.CONNECTION | ErrorCategory.SERVER | ErrorCategory.MALFORMED:
            return UpstreamError()
        case ErrorCategory.RATE_LIMITED:
            return UpstreamRateLimitedError(retry_after_s=error.retry_after_s)
        case ErrorCategory.BAD_REQUEST:
            # Our schema and limits passed it, the provider didn't (e.g. context too long).
            return InvalidRequestError("The upstream provider rejected the request as invalid.")
        case ErrorCategory.CONTENT_POLICY:
            return ContentPolicyError()
        case ErrorCategory.AUTH:
            # Our provider key is wrong: a gateway misconfiguration, not the client's fault.
            return InternalError()
        case _:
            assert_never(error.category)


def log_provider_error(exc: ProviderError) -> None:
    """The provider's own details go to the logs, never to the client."""
    log.warning(
        "provider_error",
        provider=exc.provider,
        category=exc.category.value,
        upstream_status=exc.status,
        upstream_request_id=exc.upstream_request_id,
        detail=exc.message,
    )


async def handle_provider_error(_: Request, exc: ProviderError) -> JSONResponse:
    log_provider_error(exc)
    return error_response(gateway_error_for(exc))


def register_exception_handlers(app: FastAPI) -> None:
    """Unhandled exceptions are not handled here but in RequestContextMiddleware: Starlette
    runs its catch-all handler outside our middleware, where the request id is gone."""
    app.exception_handler(GatewayError)(handle_gateway_error)
    app.exception_handler(ProviderError)(handle_provider_error)
    app.exception_handler(RequestValidationError)(handle_validation_error)
    app.exception_handler(StarletteHTTPException)(handle_http_exception)
