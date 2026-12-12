"""What to do after a failed provider attempt: retry it, fall back, or give up.

PROJECT_PLAN §5.1 as code. One pure function, ``classify``: a ``ProviderError`` and a
few facts about the request in, a ``RetryDecision`` out. No I/O, no clock, no state, so
the whole policy is one table-driven test (``tests/unit/test_retry_classification.py``).

The three answers:

* **RETRY**: the same candidate again, after a backoff. For failures that are
  likely gone a moment later: timeouts, dropped connections, 5xx, a short Retry-After.
* **FALLBACK**: skip to the next candidate. For failures specific to *this* candidate
  that waiting won't fix (our key for this provider is bad, it doesn't know the model,
  it asks us to back off longer than we can wait), but that another may not have.
* **FAIL**: stop and answer the client. For failures any candidate would repeat (the
  request itself is invalid, or refused by a safety system), and when retrying can't
  be done safely or in time.

The executor applies the limits this function doesn't know about: attempts per
request, the retry budget, open circuit breakers. A RETRY that would exceed them
becomes a fallback or a failure there.
"""

from dataclasses import dataclass
from enum import StrEnum
from typing import assert_never

from gateway.domain import ErrorCategory, ProviderError


class RetryAction(StrEnum):
    RETRY = "retry"
    FALLBACK = "fallback"
    FAIL = "fail"


@dataclass(frozen=True, slots=True)
class RetryDecision:
    action: RetryAction
    # Machine-readable why, for logs, metrics and trace attributes.
    reason: str
    # RETRY only: the provider's Retry-After. The backoff waits at least this long.
    retry_after_s: float | None = None


def _retry(reason: str, retry_after_s: float | None = None) -> RetryDecision:
    return RetryDecision(RetryAction.RETRY, reason, retry_after_s)


def _fallback(reason: str) -> RetryDecision:
    return RetryDecision(RetryAction.FALLBACK, reason)


def _fail(reason: str) -> RetryDecision:
    return RetryDecision(RetryAction.FAIL, reason)


def classify(
    error: ProviderError,
    *,
    time_left_s: float,
    max_retry_after_s: float,
    committed: bool = False,
) -> RetryDecision:
    """Decide what to do after ``error``.

    ``time_left_s``: what remains of the request deadline. ``max_retry_after_s``: the
    longest Retry-After worth waiting for rather than trying another candidate.
    ``committed``: whether any of this attempt's output has already reached the client.
    """
    if committed:
        # The client has part of an answer. A second attempt would produce a different
        # one, and there is no splicing it onto the first: report the error in-stream.
        return _fail("after_first_token")
    decision = _by_category(error, time_left_s=time_left_s, max_wait_s=max_retry_after_s)
    if decision.action is not RetryAction.FAIL and time_left_s <= 0:
        # Checked after the category, so a fatal error keeps its real reason in the logs.
        return _fail("deadline_exceeded")
    return decision


def _by_category(error: ProviderError, *, time_left_s: float, max_wait_s: float) -> RetryDecision:
    match error.category:
        case ErrorCategory.TIMEOUT:
            return _retry("timeout")
        case ErrorCategory.CONNECTION:
            # Refused, reset, closed early: the request never completed, so repeating it
            # can't cause a duplicate answer.
            return _retry("connection")
        case ErrorCategory.SERVER if error.status == 501:
            # "Not implemented" won't become implemented in a second.
            return _fallback("not_implemented")
        case ErrorCategory.SERVER:
            # 500, 502, 503, 504, Anthropic's 529 "overloaded", and an error event at the
            # very start of a stream (status 200).
            return _retry("server_error")
        case ErrorCategory.MALFORMED:
            # A 2xx we couldn't parse is most often a format change or a bug, and the
            # same candidate tends to repeat it. Another one is the better bet.
            return _fallback("malformed_response")
        case ErrorCategory.RATE_LIMITED:
            return _rate_limited(error, time_left_s=time_left_s, max_wait_s=max_wait_s)
        case ErrorCategory.AUTH:
            # Our key for *this* provider is wrong, or its billing is (402, insufficient
            # quota). The client did nothing wrong, and other providers have their own keys.
            return _fallback("provider_auth")
        case ErrorCategory.BAD_REQUEST if error.status == 404:
            # This provider doesn't know the model: a mistake in this candidate's
            # config, not in the client's request. Another candidate can serve it.
            return _fallback("model_not_found")
        case ErrorCategory.BAD_REQUEST:
            # Our schema and limits passed it, but the provider didn't (context too
            # long, a bad parameter). Sending it elsewhere mostly multiplies the 400s.
            return _fail("bad_request")
        case ErrorCategory.CONTENT_POLICY:
            # Not a transient failure. And trying other providers until one agrees would
            # be shopping for the weakest safety system: refused once is refused.
            return _fail("content_policy")
        case _:
            # mypy proves this unreachable: a new ErrorCategory without a case above
            # fails type checking here.
            assert_never(error.category)


def _rate_limited(error: ProviderError, *, time_left_s: float, max_wait_s: float) -> RetryDecision:
    """Retry only when told how long to wait, and that wait is short and fits the deadline.

    Without a Retry-After we'd be guessing, and hammering a provider that has just said
    "slow down" makes it worse for everyone sharing our key: move on instead.
    """
    wait_s = error.retry_after_s
    if wait_s is None:
        return _fallback("rate_limited")
    if wait_s > max_wait_s:
        return _fallback("rate_limited_long_wait")
    if wait_s >= time_left_s:
        return _fallback("rate_limited_wait_exceeds_deadline")
    return _retry("rate_limited", retry_after_s=wait_s)
