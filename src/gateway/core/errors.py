"""The gateway's error taxonomy.

Every error a client can see is a ``GatewayError`` subclass. The class fixes the HTTP
status, the OpenAI-style ``type``, our machine-readable ``code`` and whether retrying
the same request can succeed; the instance carries only what varies (message, Retry-After).

The full taxonomy is pinned in tests/unit/test_errors.py.
"""

import math
from dataclasses import asdict, dataclass
from typing import Any, ClassVar, Literal

ErrorType = Literal[
    "invalid_request_error",
    "authentication_error",
    "permission_error",
    "not_found_error",
    "rate_limit_error",
    "api_error",
]


@dataclass(frozen=True, slots=True)
class ErrorBody:
    """What the client receives, inside ``{"error": {...}}``."""

    type: ErrorType
    code: str
    message: str
    request_id: str | None
    retryable: bool

    def to_envelope(self) -> dict[str, dict[str, Any]]:
        return {"error": asdict(self)}


class GatewayError(Exception):
    """Base for every error a client can see. Subclasses override the class attributes."""

    status: ClassVar[int] = 500
    error_type: ClassVar[ErrorType] = "api_error"
    code: ClassVar[str] = "internal_error"
    retryable: ClassVar[bool] = False
    default_message: ClassVar[str] = "Internal server error."

    def __init__(self, message: str | None = None, *, retry_after_s: float | None = None) -> None:
        self.message = message or self.default_message
        self.retry_after_s = retry_after_s
        super().__init__(self.message)

    def to_body(self, request_id: str | None) -> ErrorBody:
        return ErrorBody(
            type=self.error_type,
            code=self.code,
            message=self.message,
            request_id=request_id,
            retryable=self.retryable,
        )

    def headers(self) -> dict[str, str]:
        # The OpenAI SDKs obey this header before their own status-code rules. Without it
        # they retry every 5xx and 429, including errors that can never succeed (a spent
        # budget, a misconfigured provider key), multiplying load for nothing.
        headers = {"x-should-retry": "true" if self.retryable else "false"}
        if self.retry_after_s is not None:
            # Whole seconds only; round up so clients never come back too early.
            headers["Retry-After"] = str(max(0, math.ceil(self.retry_after_s)))
        return headers


# 4xx: the client must change something before retrying (except where noted).


class InvalidRequestError(GatewayError):
    status = 400
    error_type = "invalid_request_error"
    code = "invalid_request"
    default_message = "The request is invalid."


class RequestTooLargeError(InvalidRequestError):
    status = 413
    code = "request_too_large"
    default_message = "The request body is too large."


class TooManyMessagesError(InvalidRequestError):
    code = "too_many_messages"
    default_message = "The request has too many messages."


class ContentTooLongError(InvalidRequestError):
    code = "content_too_long"
    default_message = "The messages contain too much text."


class MaxTokensTooLargeError(InvalidRequestError):
    code = "max_tokens_too_large"
    default_message = "The requested output token limit is too large."


class InvalidDeadlineError(InvalidRequestError):
    code = "invalid_deadline"
    default_message = "X-Request-Deadline must be a positive number of seconds."


class InvalidIdempotencyKeyError(InvalidRequestError):
    code = "invalid_idempotency_key"
    default_message = "The Idempotency-Key header is invalid."


class IdempotencyKeyReusedError(InvalidRequestError):
    """The key was already used for a different request body. Retrying can't help: the
    client must use a new key for a new request."""

    status = 422
    code = "idempotency_key_reused"
    default_message = "This idempotency key was already used for a different request."


class InvalidConfigError(InvalidRequestError):
    """A config reload was asked for, and the files on disk can't be used. The message
    lists the problems: only admin keys get this far."""

    status = 422
    code = "invalid_config"
    default_message = "The config files are invalid. The config in use was kept."


class ContentPolicyError(InvalidRequestError):
    code = "content_policy_violation"
    default_message = "The provider refused this request under its content policy."


class AuthenticationError(GatewayError):
    status = 401
    error_type = "authentication_error"
    code = "invalid_api_key"
    default_message = "Missing or invalid API key."

    def headers(self) -> dict[str, str]:
        # RFC 9110: a 401 must say which authentication scheme to use.
        return {**super().headers(), "WWW-Authenticate": "Bearer"}


class PermissionDeniedError(GatewayError):
    status = 403
    error_type = "permission_error"
    code = "permission_denied"
    default_message = "This API key is not allowed to do that."


class AliasNotAllowedError(PermissionDeniedError):
    code = "alias_not_allowed"
    default_message = "This API key is not allowed to use that model."


class ModelNotPricedError(PermissionDeniedError):
    """A key with a spending budget asked for a model with no price: its cost can't be
    known, so it can't be held to the budget. Fixed by adding the price, not by retrying."""

    code = "model_not_priced"
    default_message = "This API key has a spending budget, and that model has no price."


class NotFoundError(GatewayError):
    status = 404
    error_type = "not_found_error"
    code = "not_found"
    default_message = "Not found."


class ModelNotFoundError(GatewayError):
    """An unknown model alias. Same status, type and code as OpenAI's for an unknown model."""

    status = 404
    error_type = "invalid_request_error"
    code = "model_not_found"
    default_message = "The model does not exist."


class NoCapableCandidateError(InvalidRequestError):
    """No model behind the alias can serve this request (a feature it lacks, or a
    context window too small). Retrying the same request can't help."""

    code = "no_capable_candidate"
    default_message = "No model behind this alias can serve the request."


class MethodNotAllowedError(InvalidRequestError):
    status = 405
    code = "method_not_allowed"
    default_message = "Method not allowed."


class ConflictError(GatewayError):
    status = 409
    error_type = "invalid_request_error"
    code = "conflict"
    default_message = "The request conflicts with the current state."


class IdempotencyInProgressError(ConflictError):
    code = "idempotency_in_progress"
    retryable = True  # the first request will finish; retrying then replays its result
    default_message = "A request with this idempotency key is still in progress."


class RateLimitedError(GatewayError):
    status = 429
    error_type = "rate_limit_error"
    code = "rate_limited"
    retryable = True
    default_message = "Rate limit exceeded."


class BudgetExceededError(RateLimitedError):
    code = "budget_exceeded"
    retryable = False  # a spent budget doesn't refill in seconds; retrying only adds load
    default_message = "The spending budget for this key is exhausted."

    def __init__(
        self,
        message: str | None = None,
        *,
        retry_after_s: float | None = None,
        scope: str | None = None,
    ) -> None:
        super().__init__(message, retry_after_s=retry_after_s)
        self.scope = scope  # whose budget: "key" or "tenant"; for metrics


# 5xx: our side or upstream failed.


class InternalError(GatewayError):
    """A bug. The message is always generic: details go to the logs, never to the client."""


class UpstreamError(GatewayError):
    status = 502
    code = "upstream_error"
    retryable = True
    default_message = "The upstream provider failed to answer. Retry later."


class ServiceUnavailableError(GatewayError):
    status = 503
    code = "service_unavailable"
    retryable = True
    default_message = "The service is temporarily unavailable."


class OverloadedError(ServiceUnavailableError):
    code = "overloaded"
    default_message = "The gateway is overloaded. Retry later."


class UpstreamRateLimitedError(ServiceUnavailableError):
    """The provider is rate-limiting *us*. Not a 429: the client is within its own limits."""

    code = "upstream_rate_limited"
    default_message = "The upstream provider is rate-limiting the gateway. Retry later."


class BudgetUnavailableError(ServiceUnavailableError):
    """The key has a spending budget and its counters can't be reached (Redis is down).
    Budgets fail closed: an unchecked request could spend money that can't be taken back."""

    code = "budget_unavailable"
    default_message = "Spending budgets can't be checked right now. Retry later."


class IdempotencyUnavailableError(ServiceUnavailableError):
    """The request has an idempotency key and its record can't be reached (Redis is down).
    Fails closed: run unrecorded, a retry of it would run, and be charged, twice."""

    code = "idempotency_unavailable"
    default_message = "Idempotency keys can't be checked right now. Retry later."


class UsageUnavailableError(ServiceUnavailableError):
    """Usage can't be read (PostgreSQL is down). Requests are unaffected: only the report
    is unavailable."""

    code = "usage_unavailable"
    default_message = "Usage can't be read right now. Retry later."


class AllProvidersUnavailableError(ServiceUnavailableError):
    code = "all_providers_unavailable"
    default_message = "No provider is currently available for this model."


class UpstreamTimeoutError(GatewayError):
    status = 504
    code = "upstream_timeout"
    retryable = True
    default_message = "The upstream provider did not respond in time."
