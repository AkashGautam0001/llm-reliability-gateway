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
from collections.abc import AsyncGenerator, AsyncIterator
from dataclasses import replace

from gateway.api.convert import to_chat_completion_chunks
from gateway.api.errors import gateway_error_for, log_provider_error
from gateway.core.context import current_request_context, get_request_id
from gateway.domain import ChatChunk, ProviderError, UsageMeter

# no-cache: nobody may store a stream. X-Accel-Buffering: no tells nginx (and proxies
# that copy its convention) to pass each event on at once instead of collecting the
# response into a buffer first, which would turn a stream back into one late answer.
STREAM_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
MEDIA_TYPE = "text/event-stream"


def sse_event(data: str) -> bytes:
    return f"data: {data}\n\n".encode()


DONE_EVENT = sse_event("[DONE]")


async def first_chunk(chunks: AsyncIterator[ChatChunk]) -> ChatChunk | None:
    """Wait for the first chunk; ``None`` if the stream ended without any. A
    ``ProviderError`` raised here happens before the response starts."""
    try:
        return await anext(chunks)
    except StopAsyncIteration:
        return None


def _record_outcome(outcome: str) -> None:
    context = current_request_context()
    if context is not None:
        context.stream_outcome = outcome


def _record_usage(meter: UsageMeter) -> None:
    context = current_request_context()
    if context is not None:
        usage, estimated = meter.settle()
        context.record_usage(usage, estimated=estimated)


async def sse_body(
    first: ChatChunk | None,
    chunks: AsyncIterator[ChatChunk],
    *,
    id: str,
    created: int,
    model: str,
    include_usage: bool,
    meter: UsageMeter,
) -> AsyncIterator[bytes]:
    """The response body: one event per wire chunk, then ``[DONE]``.

    The server pulls the next event only after sending the previous one, and we pull
    the next chunk from the provider only when asked: a slow client slows the upstream
    read down instead of piling chunks up in memory (backpressure). If the client goes
    away, the server cancels us at an ``await``; ``finally`` then closes the provider's
    stream, which closes the upstream connection.

    ``meter`` sees every chunk, so ``finally`` can record the usage however the stream
    ends: the provider's count, or an estimate if it never came.
    """
    # Like OpenAI: with include_usage, every chunk has "usage" (null until the last);
    # without it, the key is absent and the usage chunk is not sent at all.
    exclude = None if include_usage else {"usage"}
    is_first = True
    try:
        pending = [first] if first is not None else []
        async for chunk in _chain(pending, chunks):
            meter.observe(chunk)  # before the usage is stripped below
            if not include_usage and chunk.usage is not None:
                chunk = replace(chunk, usage=None)
            for wire_chunk in to_chat_completion_chunks(
                chunk, id=id, created=created, model=model, first=is_first
            ):
                yield sse_event(wire_chunk.model_dump_json(exclude=exclude))
            is_first = False
        yield DONE_EVENT
        _record_outcome("completed")
    except ProviderError as exc:
        log_provider_error(exc)
        error = gateway_error_for(exc)
        _record_outcome(f"upstream_error:{error.code}")
        yield sse_event(json.dumps(error.to_body(get_request_id()).to_envelope()))
    except asyncio.CancelledError:
        _record_outcome("client_disconnected")
        raise  # the task must still end as cancelled
    finally:
        # Every exit passes here: completed, error event, or cancelled.
        _record_usage(meter)
        if isinstance(chunks, AsyncGenerator):
            await chunks.aclose()


async def _chain(head: list[ChatChunk], rest: AsyncIterator[ChatChunk]) -> AsyncIterator[ChatChunk]:
    for chunk in head:
        yield chunk
    async for chunk in rest:
        yield chunk
