import pytest

from gateway.core import errors
from gateway.core.errors import ErrorBody, GatewayError

# The contract clients rely on. Changing a row here is an API change.
TAXONOMY: list[tuple[type[GatewayError], int, str, str, bool]] = [
    (errors.InvalidRequestError, 400, "invalid_request_error", "invalid_request", False),
    (errors.RequestTooLargeError, 413, "invalid_request_error", "request_too_large", False),
    (errors.TooManyMessagesError, 400, "invalid_request_error", "too_many_messages", False),
    (errors.ContentTooLongError, 400, "invalid_request_error", "content_too_long", False),
    (errors.InvalidDeadlineError, 400, "invalid_request_error", "invalid_deadline", False),
    (
        errors.MaxTokensTooLargeError,
        400,
        "invalid_request_error",
        "max_tokens_too_large",
        False,
    ),
    (errors.MethodNotAllowedError, 405, "invalid_request_error", "method_not_allowed", False),
    (
        errors.ContentPolicyError,
        400,
        "invalid_request_error",
        "content_policy_violation",
        False,
    ),
    (
        errors.InvalidIdempotencyKeyError,
        400,
        "invalid_request_error",
        "invalid_idempotency_key",
        False,
    ),
    (
        errors.IdempotencyKeyReusedError,
        422,
        "invalid_request_error",
        "idempotency_key_reused",
        False,
    ),
    (errors.AuthenticationError, 401, "authentication_error", "invalid_api_key", False),
    (errors.PermissionDeniedError, 403, "permission_error", "permission_denied", False),
    (errors.AliasNotAllowedError, 403, "permission_error", "alias_not_allowed", False),
    (errors.ModelNotPricedError, 403, "permission_error", "model_not_priced", False),
    (errors.NotFoundError, 404, "not_found_error", "not_found", False),
    (errors.ModelNotFoundError, 404, "invalid_request_error", "model_not_found", False),
    (errors.NoCapableCandidateError, 400, "invalid_request_error", "no_capable_candidate", False),
    (errors.ConflictError, 409, "invalid_request_error", "conflict", False),
    (errors.InvalidConfigError, 422, "invalid_request_error", "invalid_config", False),
    (
        errors.IdempotencyInProgressError,
        409,
        "invalid_request_error",
        "idempotency_in_progress",
        True,
    ),
    (errors.RateLimitedError, 429, "rate_limit_error", "rate_limited", True),
    (errors.BudgetExceededError, 429, "rate_limit_error", "budget_exceeded", False),
    (errors.InternalError, 500, "api_error", "internal_error", False),
    (errors.UpstreamError, 502, "api_error", "upstream_error", True),
    (errors.ServiceUnavailableError, 503, "api_error", "service_unavailable", True),
    (errors.OverloadedError, 503, "api_error", "overloaded", True),
    (errors.UpstreamRateLimitedError, 503, "api_error", "upstream_rate_limited", True),
    (errors.BudgetUnavailableError, 503, "api_error", "budget_unavailable", True),
    (errors.IdempotencyUnavailableError, 503, "api_error", "idempotency_unavailable", True),
    (errors.UsageUnavailableError, 503, "api_error", "usage_unavailable", True),
    (
        errors.AllProvidersUnavailableError,
        503,
        "api_error",
        "all_providers_unavailable",
        True,
    ),
    (errors.UpstreamTimeoutError, 504, "api_error", "upstream_timeout", True),
]


def all_subclasses(cls: type[GatewayError]) -> set[type[GatewayError]]:
    direct = set(cls.__subclasses__())
    return direct.union(*(all_subclasses(sub) for sub in direct))


@pytest.mark.parametrize(("cls", "status", "error_type", "code", "retryable"), TAXONOMY)
def test_taxonomy(
    cls: type[GatewayError], status: int, error_type: str, code: str, retryable: bool
) -> None:
    assert (cls.status, cls.error_type, cls.code, cls.retryable) == (
        status,
        error_type,
        code,
        retryable,
    )


def test_every_error_class_is_in_the_taxonomy() -> None:
    assert all_subclasses(GatewayError) == {row[0] for row in TAXONOMY}


def test_codes_are_unique() -> None:
    codes = [row[3] for row in TAXONOMY]
    assert len(codes) == len(set(codes))


def test_message_defaults_per_class_and_can_be_overridden() -> None:
    assert errors.RateLimitedError().message == "Rate limit exceeded."
    assert errors.RateLimitedError("Slow down.").message == "Slow down."
    assert str(errors.RateLimitedError("Slow down.")) == "Slow down."


def test_class_attributes_are_shared_and_instance_attributes_are_not() -> None:
    first = errors.RateLimitedError("a", retry_after_s=1)
    second = errors.RateLimitedError("b")

    assert first.code is second.code  # defined once, on the class
    assert (first.message, second.message) == ("a", "b")
    assert (first.retry_after_s, second.retry_after_s) == (1, None)


def test_subclass_is_caught_by_its_parent() -> None:
    with pytest.raises(errors.RateLimitedError):
        raise errors.BudgetExceededError


def test_to_body_builds_the_envelope() -> None:
    body = errors.OverloadedError().to_body("req-1")

    assert body.to_envelope() == {
        "error": {
            "type": "api_error",
            "code": "overloaded",
            "message": "The gateway is overloaded. Retry later.",
            "request_id": "req-1",
            "retryable": True,
        }
    }


def test_error_body_is_immutable() -> None:
    body = errors.NotFoundError().to_body(None)

    with pytest.raises(AttributeError):
        body.code = "other"  # type: ignore[misc]
    assert isinstance(body, ErrorBody)


@pytest.mark.parametrize(("error_class", "status", "error_type", "code", "retryable"), TAXONOMY)
def test_should_retry_header_follows_retryable(
    error_class: type[GatewayError], status: int, error_type: str, code: str, retryable: bool
) -> None:
    assert error_class().headers()["x-should-retry"] == ("true" if retryable else "false")


@pytest.mark.parametrize(
    ("retry_after_s", "header"), [(None, None), (0, "0"), (1.2, "2"), (30, "30"), (-5, "0")]
)
def test_retry_after_header_rounds_up_to_whole_seconds(
    retry_after_s: float | None, header: str | None
) -> None:
    error = errors.RateLimitedError(retry_after_s=retry_after_s)

    assert error.headers().get("Retry-After") == header
