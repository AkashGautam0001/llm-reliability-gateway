"""Per-key request rate limiting: a 429 ``rate_limited`` before any upstream call.

A route dependency on the chat endpoint. It runs after authentication (it needs the
key) and before the body is acted on, so a throttled request costs one Redis round-trip
and nothing upstream.
"""

from typing import Annotated

from fastapi import Depends, Request
from redis.exceptions import RedisError

from gateway.api.dependencies import PrincipalDep, SettingsDep
from gateway.core.errors import RateLimitedError
from gateway.core.logging import get_logger
from gateway.limits import Bucket, RateLimiter

log = get_logger("gateway.limits")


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
    if not decision.allowed:
        raise RateLimitedError(
            f"Rate limit reached: {rpm} requests per minute for this API key.",
            retry_after_s=decision.retry_after_s,
        )
