"""The retry policy (PROJECT_PLAN §5.1) as one error matrix: every kind of provider
failure, and what the gateway does about it."""

import dataclasses
from pathlib import Path

import pytest
from pydantic import SecretStr

from gateway.domain import ChatRequest, ErrorCategory, ProviderError
from gateway.domain.chat import Message, Role, TextPart
from gateway.providers import Provider
from gateway.providers.anthropic import AnthropicProvider
from gateway.providers.openai import OpenAIProvider
from gateway.resilience.retry import RetryAction, RetryDecision, classify
from gateway.settings import AnthropicSettings, OpenAISettings
from tests.replay import FIXTURES, Replay

RETRY, FALLBACK, FAIL = RetryAction.RETRY, RetryAction.FALLBACK, RetryAction.FAIL
ROOMY_S = 60.0  # plenty of deadline left
MAX_WAIT_S = 3.0  # the longest Retry-After worth waiting for


def error(
    category: ErrorCategory, status: int | None = None, retry_after_s: float | None = None
) -> ProviderError:
    return ProviderError(
        category, "detail", provider="p", status=status, retry_after_s=retry_after_s
    )


def decide(
    err: ProviderError, *, time_left_s: float = ROOMY_S, committed: bool = False
) -> RetryDecision:
    return classify(err, time_left_s=time_left_s, max_retry_after_s=MAX_WAIT_S, committed=committed)


# (category, status, retry_after_s) -> (action, reason), with time to spare and nothing
# sent to the client yet.
MATRIX: list[tuple[ErrorCategory, int | None, float | None, RetryAction, str]] = [
    # transient: the same candidate again
    (ErrorCategory.TIMEOUT, None, None, RETRY, "timeout"),
    (ErrorCategory.TIMEOUT, 408, None, RETRY, "timeout"),
    (ErrorCategory.CONNECTION, None, None, RETRY, "connection"),
    (ErrorCategory.SERVER, 500, None, RETRY, "server_error"),
    (ErrorCategory.SERVER, 502, None, RETRY, "server_error"),
    (ErrorCategory.SERVER, 503, None, RETRY, "server_error"),
    (ErrorCategory.SERVER, 504, None, RETRY, "server_error"),
    (ErrorCategory.SERVER, 529, None, RETRY, "server_error"),  # Anthropic: overloaded
    (ErrorCategory.SERVER, 200, None, RETRY, "server_error"),  # error event, stream start
    (ErrorCategory.RATE_LIMITED, 429, 1.25, RETRY, "rate_limited"),
    (ErrorCategory.RATE_LIMITED, 429, 0.0, RETRY, "rate_limited"),
    (ErrorCategory.RATE_LIMITED, 429, MAX_WAIT_S, RETRY, "rate_limited"),
    # this candidate can't, another may: the next candidate
    (ErrorCategory.RATE_LIMITED, 429, None, FALLBACK, "rate_limited"),
    (ErrorCategory.RATE_LIMITED, 429, MAX_WAIT_S + 0.01, FALLBACK, "rate_limited_long_wait"),
    (ErrorCategory.SERVER, 501, None, FALLBACK, "not_implemented"),
    (ErrorCategory.MALFORMED, 200, None, FALLBACK, "malformed_response"),
    (ErrorCategory.MALFORMED, None, None, FALLBACK, "malformed_response"),
    (ErrorCategory.AUTH, 401, None, FALLBACK, "provider_auth"),
    (ErrorCategory.AUTH, 402, None, FALLBACK, "provider_auth"),
    (ErrorCategory.AUTH, 403, None, FALLBACK, "provider_auth"),
    (ErrorCategory.AUTH, 429, None, FALLBACK, "provider_auth"),  # insufficient_quota
    (ErrorCategory.BAD_REQUEST, 404, None, FALLBACK, "model_not_found"),
    # any candidate would answer the same: stop
    (ErrorCategory.BAD_REQUEST, 400, None, FAIL, "bad_request"),
    (ErrorCategory.BAD_REQUEST, 413, None, FAIL, "bad_request"),
    (ErrorCategory.BAD_REQUEST, 422, None, FAIL, "bad_request"),
    (ErrorCategory.BAD_REQUEST, None, None, FAIL, "bad_request"),  # untranslatable request
    (ErrorCategory.CONTENT_POLICY, 400, None, FAIL, "content_policy"),
]
IDS = [f"{c.value}-{s}-{ra}" for c, s, ra, _, _ in MATRIX]


@pytest.mark.parametrize(
    ("category", "status", "retry_after_s", "action", "reason"), MATRIX, ids=IDS
)
def test_error_matrix(
    category: ErrorCategory,
    status: int | None,
    retry_after_s: float | None,
    action: RetryAction,
    reason: str,
) -> None:
    decision = decide(error(category, status, retry_after_s))
    assert (decision.action, decision.reason) == (action, reason)


def test_every_category_is_in_the_matrix() -> None:
    assert {row[0] for row in MATRIX} == set(ErrorCategory)


def test_every_action_is_in_the_matrix() -> None:
    assert {row[3] for row in MATRIX} == set(RetryAction)


@pytest.mark.parametrize(
    ("category", "status", "retry_after_s", "action", "reason"), MATRIX, ids=IDS
)
def test_nothing_is_retried_once_the_client_has_output(
    category: ErrorCategory,
    status: int | None,
    retry_after_s: float | None,
    action: RetryAction,
    reason: str,
) -> None:
    decision = decide(error(category, status, retry_after_s), committed=True)
    assert (decision.action, decision.reason) == (FAIL, "after_first_token")


@pytest.mark.parametrize(
    ("category", "status", "retry_after_s", "action", "reason"), MATRIX, ids=IDS
)
@pytest.mark.parametrize("time_left_s", [0.0, -1.0])
def test_with_no_time_left_everything_fails_keeping_fatal_reasons(
    category: ErrorCategory,
    status: int | None,
    retry_after_s: float | None,
    action: RetryAction,
    reason: str,
    time_left_s: float,
) -> None:
    decision = decide(error(category, status, retry_after_s), time_left_s=time_left_s)
    assert decision.action is FAIL
    # A fatal error still says what it was; anything else ran out of time.
    assert decision.reason == (reason if action is FAIL else "deadline_exceeded")


# --- Retry-After against the deadline ---------------------------------------------------------


def test_a_retry_carries_the_providers_wait() -> None:
    decision = decide(error(ErrorCategory.RATE_LIMITED, 429, 1.25))
    assert decision.retry_after_s == 1.25


@pytest.mark.parametrize(
    ("retry_after_s", "time_left_s", "action"),
    [
        (1.0, 1.5, RETRY),  # fits, with time for the attempt after it
        (1.0, 1.0, FALLBACK),  # waiting would use up the whole deadline
        (2.0, 1.0, FALLBACK),  # waiting would run past it
        (0.0, 0.1, RETRY),  # "retry now"
    ],
)
def test_retry_after_must_fit_the_deadline(
    retry_after_s: float, time_left_s: float, action: RetryAction
) -> None:
    decision = decide(
        error(ErrorCategory.RATE_LIMITED, 429, retry_after_s), time_left_s=time_left_s
    )
    assert decision.action is action
    if action is FALLBACK:
        assert decision.reason == "rate_limited_wait_exceeds_deadline"


def test_only_retries_carry_a_wait() -> None:
    for category, status, retry_after_s, _, _ in MATRIX:
        decision = decide(error(category, status, retry_after_s))
        if decision.action is not RETRY or category is not ErrorCategory.RATE_LIMITED:
            assert decision.retry_after_s is None, decision


def test_a_decision_is_an_immutable_value() -> None:
    decision = decide(error(ErrorCategory.TIMEOUT))
    assert decision == decide(error(ErrorCategory.TIMEOUT))
    with pytest.raises(dataclasses.FrozenInstanceError):
        decision.action = FAIL  # type: ignore[misc]


# --- recorded provider errors, through the real adapters ----------------------------------------

REQUEST = ChatRequest(model="fast", messages=(Message(role=Role.USER, content=(TextPart("hi"),)),))

# Every recorded error, and what we do about it. A new fixture without a row here fails
# test_every_recorded_error_is_classified.
RECORDED: dict[str, tuple[RetryAction, str]] = {
    "openai/errors/bad_gateway_html.json": (RETRY, "server_error"),
    "openai/errors/content_policy_violation.json": (FAIL, "content_policy"),
    "openai/errors/context_length_exceeded.json": (FAIL, "bad_request"),
    "openai/errors/insufficient_quota.json": (FALLBACK, "provider_auth"),
    "openai/errors/invalid_api_key.json": (FALLBACK, "provider_auth"),
    "openai/errors/model_not_found.json": (FALLBACK, "model_not_found"),
    "openai/errors/overloaded.json": (RETRY, "server_error"),
    "openai/errors/rate_limit_exceeded.json": (RETRY, "rate_limited"),  # retry-after-ms 1250
    "openai/errors/server_error.json": (RETRY, "server_error"),
    "anthropic/errors/api_error.json": (RETRY, "server_error"),
    "anthropic/errors/authentication_error.json": (FALLBACK, "provider_auth"),
    "anthropic/errors/billing_error.json": (FALLBACK, "provider_auth"),
    "anthropic/errors/invalid_request_error.json": (FAIL, "bad_request"),
    "anthropic/errors/not_found_error.json": (FALLBACK, "model_not_found"),
    "anthropic/errors/overloaded_error.json": (RETRY, "server_error"),  # 529
    "anthropic/errors/permission_error.json": (FALLBACK, "provider_auth"),
    "anthropic/errors/rate_limit_error.json": (FALLBACK, "rate_limited_long_wait"),  # 7 s
    "anthropic/errors/request_too_large.json": (FAIL, "bad_request"),
}


def adapter(fixture: str, replay: Replay) -> Provider:
    key = SecretStr("sk-test")
    if fixture.startswith("openai/"):
        return OpenAIProvider(replay.client(), OpenAISettings(api_key=key))
    return AnthropicProvider(replay.client(), AnthropicSettings(api_key=key))


def test_every_recorded_error_is_classified() -> None:
    recorded = {p.relative_to(FIXTURES).as_posix() for p in FIXTURES.glob("*/errors/*.json")}
    assert recorded == set(RECORDED)


@pytest.mark.parametrize(("fixture", "expected"), RECORDED.items(), ids=RECORDED.keys())
async def test_recorded_error(fixture: str, expected: tuple[RetryAction, str]) -> None:
    replay = Replay(Path(FIXTURES / fixture))
    provider = adapter(fixture, replay)
    with pytest.raises(ProviderError) as info:
        await provider.complete(REQUEST, model="some-model")
    decision = decide(info.value)
    assert (decision.action, decision.reason) == expected
