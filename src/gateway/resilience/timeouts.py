"""Layered timeouts for one provider attempt, each clamped to the request's deadline.

The layers, from the routing config's ``timeouts`` for the candidate:

* **connect** (``connect_s``): to open a connection, enforced by the HTTP client. A
  provider that can't even be reached fails in seconds, leaving time to fall back.
* **first token** (``ttft_s``, streams): from the start of the attempt to the first
  chunk. Covers connecting, the response headers and the model "thinking".
* **idle** (``idle_s``, streams): the longest silence between two chunks. A stream that
  keeps talking may run as long as it likes; one that stalls is cut.
* **total** (``total_s``): the whole non-streamed call. For a stream it bounds the wait
  for the first chunk (with ``ttft_s``): once a chunk has been relayed there's no
  falling back, so from then on only the idle gap and the deadline apply. A two-minute
  answer that keeps flowing is a success, not a timeout.

Every layer is clamped to the request deadline: no attempt outlives the request.

The socket-level limits (``CallTimeouts``) are only a backstop for these: the
``asyncio.timeout`` around each await is what decides, so the rules don't depend on
how a particular adapter or HTTP client counts time.
"""

import asyncio
from collections.abc import AsyncGenerator

from gateway.core.deadline import Deadline
from gateway.domain import ChatChunk, ChatRequest, ChatResult, ErrorCategory, ProviderError
from gateway.providers import CallTimeouts, Provider
from gateway.routing.config import Timeouts


def call_timeouts(timeouts: Timeouts, deadline: Deadline, *, streaming: bool) -> CallTimeouts:
    """The socket limits for one attempt. Read: the longest any single wait may take, so
    the whole call (JSON) or the longer of first token and idle gap (streams)."""
    read_s = max(timeouts.ttft_s, timeouts.idle_s) if streaming else timeouts.total_s
    return CallTimeouts(connect_s=deadline.clamp(timeouts.connect_s), read_s=deadline.clamp(read_s))


def _timeout_error(
    provider: str, what: str, limit_s: float, *, layer: str, by_deadline: bool
) -> ProviderError:
    reason = "the request deadline" if by_deadline else "its timeout"
    return ProviderError(
        ErrorCategory.TIMEOUT,
        f"{what} did not arrive within {limit_s:.3g}s ({reason})",
        provider=provider,
        timeout="deadline" if by_deadline else layer,
    )


async def complete_within(
    provider: Provider,
    request: ChatRequest,
    *,
    model: str,
    timeouts: Timeouts,
    deadline: Deadline,
) -> ChatResult:
    """``provider.complete`` bounded by ``total_s`` and the deadline.

    A timeout is a ``ProviderError`` of category TIMEOUT, like any other provider failure,
    so retry, fallback and the client's 504 treat it the same way.
    """
    limit_s = deadline.clamp(timeouts.total_s)
    by_deadline = limit_s < timeouts.total_s
    if limit_s <= 0:  # nothing left: don't start a call we can't wait for
        raise _timeout_error(provider.name, "the response", 0, layer="total", by_deadline=True)
    http_timeouts = call_timeouts(timeouts, deadline, streaming=False)
    timer = asyncio.timeout(limit_s)
    try:
        async with timer:
            return await provider.complete(request, model=model, timeouts=http_timeouts)
    except TimeoutError:
        if not timer.expired():
            raise  # some other TimeoutError: not ours to relabel
        raise _timeout_error(
            provider.name, "the response", limit_s, layer="total", by_deadline=by_deadline
        ) from None


async def stream_within(
    provider: Provider,
    request: ChatRequest,
    *,
    model: str,
    timeouts: Timeouts,
    deadline: Deadline,
) -> AsyncGenerator[ChatChunk, None]:
    """``provider.stream``, with the first chunk bounded by ``min(ttft_s, total_s)`` and
    each later chunk by ``idle_s``, all clamped to the deadline.

    Only the wait for the provider is timed, never the time our caller takes to accept a
    chunk: a slow client applies backpressure, and that must not count as the provider
    being idle. On a timeout the provider's stream is cancelled where it waits, which
    closes the upstream connection, and a TIMEOUT ``ProviderError`` is raised.
    """
    chunks = provider.stream(
        request, model=model, timeouts=call_timeouts(timeouts, deadline, streaming=True)
    )
    first_s = min(timeouts.ttft_s, timeouts.total_s)  # equal unless misconfigured: ttft ≤ total
    limit_s, what, layer = deadline.clamp(first_s), "the first token", "ttft"
    by_deadline = limit_s < first_s
    try:
        while True:
            if limit_s <= 0:
                # asyncio.timeout(0) still lets an already-buffered chunk through.
                raise _timeout_error(provider.name, what, 0, layer=layer, by_deadline=True)
            timer = asyncio.timeout(limit_s)
            try:
                async with timer:
                    chunk = await anext(chunks)
            except StopAsyncIteration:
                return
            except TimeoutError:
                if not timer.expired():
                    raise
                raise _timeout_error(
                    provider.name, what, limit_s, layer=layer, by_deadline=by_deadline
                ) from None
            yield chunk
            limit_s, what, layer = deadline.clamp(timeouts.idle_s), "the next chunk", "idle"
            by_deadline = limit_s < timeouts.idle_s
    finally:
        # Already closed after a timeout (the cancellation ended it) or at the end; not if
        # *our* caller stopped early. Closing ends the upstream call either way.
        if isinstance(chunks, AsyncGenerator):
            await chunks.aclose()
