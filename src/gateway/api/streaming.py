"""Relaying a provider's stream to the client as Server-Sent Events, OpenAI style.

The rule that shapes everything here: once the first byte is sent, the status (200) and
headers can't change. So:

* we wait for the provider's *first chunk* before answering. A failure before it (a 429,
  a refused connection, a timeout) is still a normal JSON error with the right status;
* after it, a failure can only be reported *inside* the stream: an ``error`` event (what
  OpenAI sends; the SDKs raise on it), with no ``[DONE]``, so no client mistakes a
  truncated answer for a complete one.
"""

import asyncio
import json
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from dataclasses import replace
from decimal import Decimal

from starlette.types import Receive

from gateway.api.budgets import settle_budget
from gateway.api.convert import to_chat_completion_chunks
from gateway.api.errors import gateway_error_for, log_provider_error
from gateway.api.rate_limit import settle_tokens
from gateway.cache.replay import StreamRecorder
from gateway.core.context import current_request_context, get_request_id
from gateway.cost import Price, cost_or_none
from gateway.domain import ChatChunk, ChatResult, ProviderError, Usage, UsageMeter
from gateway.limits import TokenReservation
from gateway.limits.budget import BudgetReservation

# no-cache: nobody may store a stream. X-Accel-Buffering: no tells nginx (and proxies
# that copy its convention) to pass each event on at once instead of collecting the
# response into a buffer first, which would turn a stream back into one late answer.
STREAM_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
MEDIA_TYPE = "text/event-stream"


def sse_event(data: str) -> bytes:
    return f"data: {data}\n\n".encode()


DONE_EVENT = sse_event("[DONE]")


# Not a real HTTP status: nginx's convention for "the client closed the connection before
# the answer". Nobody receives it; it is what the access log reports.
CLIENT_CLOSED_REQUEST = 499


class ClientDisconnectedError(Exception):
    """The client went away while we were still waiting for the provider."""


async def first_chunk(chunks: AsyncIterator[ChatChunk], receive: Receive) -> ChatChunk | None:
    """Wait for the first chunk; ``None`` if the stream ended without any. A
    ``ProviderError`` raised here happens before the response starts.

    Meanwhile, watch the client: until the response starts, nothing else does, and a
    slow first token can take many seconds. If the client leaves first, the wait for the
    chunk is cancelled, which closes the upstream call (no tokens generated for nobody),
    and ``ClientDisconnectedError`` is raised.
    """
    chunk = asyncio.create_task(_next_or_none(chunks))
    disconnect = asyncio.create_task(_until_disconnected(receive))
    try:
        await asyncio.wait((chunk, disconnect), return_when=asyncio.FIRST_COMPLETED)
    finally:
        # Also on our own cancellation: neither task may outlive this call.
        disconnect.cancel()
        if not chunk.done():
            chunk.cancel()
        await asyncio.wait((chunk, disconnect))  # until the upstream call is closed
    if chunk.cancelled():
        _record_outcome("client_disconnected")
        await _close(chunks)  # a no-op for a generator; other iterators may need it
        raise ClientDisconnectedError
    return chunk.result()  # the chunk, None, or the ProviderError raised again


async def _next_or_none(chunks: AsyncIterator[ChatChunk]) -> ChatChunk | None:
    # StopAsyncIteration is turned into None here: it can't be the result of a task.
    try:
        return await anext(chunks)
    except StopAsyncIteration:
        return None


async def _until_disconnected(receive: Receive) -> None:
    """Returns when the client has gone. By the time the route runs, the request body
    has been read, so the next message the server has for us is ``http.disconnect``."""
    while (await receive())["type"] != "http.disconnect":
        pass


async def _close(chunks: AsyncIterator[ChatChunk]) -> None:
    if isinstance(chunks, AsyncGenerator):
        await chunks.aclose()


def _record_outcome(outcome: str) -> None:
    context = current_request_context()
    if context is not None:
        context.stream_outcome = outcome


def _record_error(code: str) -> None:
    context = current_request_context()
    if context is not None:
        context.record_error(code)


def _record_first_byte() -> None:
    context = current_request_context()
    if context is not None:
        context.record_first_byte()


def _record_usage(usage: Usage, *, estimated: bool, cost: Decimal | None) -> None:
    context = current_request_context()
    if context is not None:
        context.record_usage(usage, estimated=estimated, cost=cost)


async def sse_body(
    first: ChatChunk | None,
    chunks: AsyncIterator[ChatChunk],
    *,
    id: str,
    created: int,
    model: str,
    include_usage: bool,
    meter: UsageMeter,
    reservation: TokenReservation | None = None,
    budget: BudgetReservation | None = None,
    price: Price | None = None,
    free: bool = False,
    store: Callable[[ChatResult], Awaitable[object]] | None = None,
) -> AsyncIterator[bytes]:
    """The response body: one event per wire chunk, then ``[DONE]``.

    The server pulls the next event only after sending the previous one, and we pull
    the next chunk from the provider only when asked: a slow client slows the upstream
    read down instead of piling chunks up in memory (backpressure). If the client goes
    away, the server cancels us at an ``await``; ``finally`` then closes the provider's
    stream, which closes the upstream connection.

    ``meter`` sees every chunk, so ``finally`` can record the usage however the stream
    ends: the provider's count, or an estimate if it never came. The same count settles
    the request's tokens-per-minute ``reservation``, and is costed at ``price``: in the
    usage chunk (when the client asked for it), on the request context for the log, and
    against the ``budget`` reservation. A stream cut short is costed on the estimate,
    and the log says so. A ``free`` stream (a cache hit) costs 0 whatever its usage.

    With ``store``, a stream that completes is passed to it as one ``ChatResult`` (for
    the cache), after ``[DONE]`` so the client doesn't wait for it. A stream that ends in
    an error, or without a finish reason or the provider's usage, is not.
    """
    # Like OpenAI: with include_usage, every chunk has "usage" (null until the last);
    # without it, the key is absent and the usage chunk is not sent at all.
    exclude = None if include_usage else {"usage"}
    is_first = True
    recorder = StreamRecorder() if store is not None else None

    def cost_of(usage: Usage) -> Decimal | None:
        return Decimal(0) if free else cost_or_none(usage, price)

    try:
        pending = [first] if first is not None else []
        async for chunk in _chain(pending, chunks):
            meter.observe(chunk)  # before the usage is stripped below
            if recorder is not None:
                recorder.observe(chunk)
            if not include_usage and chunk.usage is not None:
                chunk = replace(chunk, usage=None)
            cost = None if chunk.usage is None else cost_of(chunk.usage)
            for wire_chunk in to_chat_completion_chunks(
                chunk, id=id, created=created, model=model, first=is_first, cost=cost
            ):
                if is_first:
                    _record_first_byte()
                yield sse_event(wire_chunk.model_dump_json(exclude=exclude))
            is_first = False
        _record_first_byte()  # a stream with no chunks: [DONE] is its first byte
        yield DONE_EVENT
        _record_outcome("completed")
        result = None if recorder is None else recorder.result(model)
        if store is not None and result is not None:
            await store(result)
    except ProviderError as exc:
        log_provider_error(exc)
        error = gateway_error_for(exc)
        _record_outcome(f"upstream_error:{error.code}")
        _record_error(error.code)
        yield sse_event(json.dumps(error.to_body(get_request_id()).to_envelope()))
    except asyncio.CancelledError:
        _record_outcome("client_disconnected")
        raise  # the task must still end as cancelled
    finally:
        # Every exit passes here: completed, error event, or cancelled.
        usage, estimated = meter.settle()
        cost = cost_of(usage)
        _record_usage(usage, estimated=estimated, cost=cost)
        try:
            await _close(chunks)
        finally:
            # Both shielded inside: still settled if we are being cancelled.
            try:
                await settle_tokens(reservation, usage.total_tokens)
            finally:
                await settle_budget(budget, cost)


async def _chain(head: list[ChatChunk], rest: AsyncIterator[ChatChunk]) -> AsyncIterator[ChatChunk]:
    for chunk in head:
        yield chunk
    async for chunk in rest:
        yield chunk
