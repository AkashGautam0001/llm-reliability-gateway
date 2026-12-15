"""Per-key rate limiting: a 429 ``rate_limited`` before any upstream call.

Requests per minute: a route dependency on the chat endpoint. It runs after
authentication (it needs the key) and before the body is acted on, so a throttled
request costs one Redis round-trip and nothing upstream.

Tokens per minute: ``reserve_tokens``, called by the endpoint once it knows the request
(it needs the prompt), and ``settle_tokens`` once the provider has said what it used.
"""

from typing import Annotated

import tiktoken
from fastapi import Depends, Request
from redis.exceptions import RedisError

from gateway.api.dependencies import PrincipalDep, SettingsDep
from gateway.auth.principal import Principal
from gateway.core.context import RateLimitState, current_request_context
from gateway.core.errors import RateLimitedError
from gateway.core.logging import get_logger
from gateway.domain import ChatRequest
from gateway.limits import Bucket, Decision, RateLimiter, TokenReservation, count_prompt_tokens
from gateway.settings import RateLimitSettings

log = get_logger("gateway.limits")


def _state(decision: Decision) -> RateLimitState:
    return RateLimitState(decision.limit, decision.remaining, decision.reset_after_s)


async def get_rate_limiter(request: Request) -> RateLimiter | None:
    """The app's limiter, or None when rate limiting is turned off."""
    limiter: RateLimiter | None = request.app.state.rate_limiter
    return limiter


RateLimiterDep = Annotated[RateLimiter | None, Depends(get_rate_limiter)]


async def enforce_rate_limit(
    principal: PrincipalDep, limiter: RateLimiterDep, settings: SettingsDep
) -> None:
    """Take one request from the caller's bucket, or raise 429 with ``Retry-After``."""
    if limiter is None:
        return
    rpm = principal.rpm_limit or settings.rate_limit.default_rpm
    try:
        decision = await limiter.acquire(Bucket.requests_per_minute(principal.key_id, rpm))
    except RedisError as exc:
        # Fail open: a Redis outage must not take every request down with it. Briefly
        # over-admitting costs far less than refusing everyone.
        log.warning("rate_limit_unavailable", error_type=type(exc).__name__)
        return
    # On the context, the middleware puts it in the response's headers: a 200's and a 429's.
    if (context := current_request_context()) is not None:
        context.request_limit = _state(decision)
    if not decision.allowed:
        raise RateLimitedError(
            f"Rate limit reached: {rpm} requests per minute for this API key.",
            retry_after_s=decision.retry_after_s,
        )


async def reserve_tokens(
    http_request: Request, principal: Principal, request: ChatRequest
) -> TokenReservation | None:
    """Reserve the request's tokens from the caller's per-minute bucket, or raise 429.

    The estimate is the prompt plus the most the reply may use (its ``max_tokens``).
    Returns the reservation to settle, or None when there is nothing to settle (token
    limits off, or Redis unreachable: fail open, as for requests per minute).
    """
    limiter: RateLimiter | None = http_request.app.state.rate_limiter
    settings: RateLimitSettings = http_request.app.state.settings.rate_limit
    if limiter is None or not settings.tpm_enabled:
        return None
    encoding: tiktoken.Encoding | None = http_request.app.state.prompt_encoding
    estimate = count_prompt_tokens(request, encoding) + (
        request.max_tokens or settings.reply_tokens
    )
    tpm = settings.default_tpm
    try:
        decision, reservation = await limiter.reserve(
            Bucket.tokens_per_minute(principal.key_id, tpm), estimate
        )
    except RedisError as exc:
        log.warning("rate_limit_unavailable", error_type=type(exc).__name__)
        return None
    if (context := current_request_context()) is not None:
        context.token_limit = _state(decision)
    if reservation is None:
        raise RateLimitedError(
            f"Rate limit reached: {tpm} tokens per minute for this API key.",
            retry_after_s=decision.retry_after_s,
        )
    return reservation


async def settle_tokens(reservation: TokenReservation | None, used: int) -> None:
    """Square a reservation with the tokens actually used; 0 releases it whole.

    Headers not yet sent (a non-streamed answer) then report the bucket after the
    refund, not after the estimate.
    """
    if reservation is None:
        return
    tokens = await reservation.settle(used)
    context = current_request_context()
    if tokens is None or context is None or context.token_limit is None:
        return
    bucket = reservation.bucket
    context.token_limit = RateLimitState(
        bucket.capacity, tokens, (bucket.capacity - tokens) / bucket.refill_per_s
    )
