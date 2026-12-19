"""What can go wrong when calling a provider, in provider-neutral terms.

Each adapter turns its provider's failures (status codes, error bodies, httpx exceptions)
into a ``ProviderError`` with one ``ErrorCategory``. Everything after that (retry, fallback,
the circuit breaker, the error the client sees) decides from the category alone and never
looks at provider-specific details.
"""

from enum import StrEnum


class ErrorCategory(StrEnum):
    TIMEOUT = "timeout"  # no response, or no next chunk, in time
    CONNECTION = "connection"  # could not connect, or the connection dropped
    RATE_LIMITED = "rate_limited"  # 429; may carry retry_after_s
    SERVER = "server"  # 5xx: the provider failed
    MALFORMED = "malformed"  # a 2xx we could not parse
    BAD_REQUEST = "bad_request"  # 4xx: the provider rejected what we sent
    AUTH = "auth"  # 401/403: our provider key is wrong; a config problem, not the client's
    CONTENT_POLICY = "content_policy"  # refused by the provider's safety system


class ProviderError(Exception):
    """A failed provider call. Raised by adapters, never shown to clients as-is."""

    def __init__(
        self,
        category: ErrorCategory,
        message: str,
        *,
        provider: str,
        status: int | None = None,
        retry_after_s: float | None = None,
        upstream_request_id: str | None = None,
        timeout: str | None = None,
    ) -> None:
        super().__init__(message)
        self.category = category
        self.message = message
        self.provider = provider
        self.status = status
        self.retry_after_s = retry_after_s
        # The provider's own id for the failed request: what their support will ask for.
        self.upstream_request_id = upstream_request_id
        # For TIMEOUT, which limit was hit: "connect", "read", "total", "ttft", "idle" or
        # "deadline" (the request's own, when less was left than the limit allows).
        self.timeout = timeout

    def __repr__(self) -> str:
        return (
            f"ProviderError({self.category.value!r}, {self.message!r}, "
            f"provider={self.provider!r}, status={self.status!r})"
        )
