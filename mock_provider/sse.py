"""Server-Sent Events encoding, with the streaming faults applied on the way out.

Each event is ``data: <payload>`` followed by a blank line. OpenAI-style streams end
with the literal payload ``[DONE]`` instead of JSON.
"""

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable
from dataclasses import dataclass

from pydantic import BaseModel

from mock_provider.faults import StreamPacing

DONE = "[DONE]"

Sleep = Callable[[float], Awaitable[None]]


class InjectedStreamCut(ConnectionResetError):
    """Raised mid-stream so the server drops the connection."""


@dataclass
class StreamStats:
    """What reached this provider, and how streams ended. Lets tests check, for example,
    how many calls a gateway really makes, or that it stops reading when its own client
    goes away."""

    requests: int = 0  # every chat request, streamed or not, failed or not
    events: int = 0  # stream events sent
    started: int = 0
    completed: int = 0
    cut: int = 0
    cancelled: int = 0


def encode_event(data: str) -> bytes:
    return f"data: {data}\n\n".encode()


def encode_chunks(chunks: Iterable[BaseModel], *, with_usage: bool) -> Iterable[bytes]:
    """All events of a stream, ending with ``data: [DONE]``."""
    # OpenAI sends "usage": null on every chunk when usage was requested, and omits the
    # key when it wasn't.
    exclude = None if with_usage else {"usage"}
    for chunk in chunks:
        yield encode_event(chunk.model_dump_json(exclude=exclude))
    yield encode_event(DONE)


async def sse_stream(
    events: Iterable[bytes],
    *,
    pacing: StreamPacing = StreamPacing(),  # noqa: B008 - frozen dataclass, safe to share
    sleep: Sleep = asyncio.sleep,
    stats: StreamStats | None = None,
) -> AsyncIterator[bytes]:
    """Yield events one at a time, pausing and cutting as ``pacing`` says.

    An async generator: the server pulls one event, sends it, then asks for the next.
    If the client disconnects, Starlette cancels the task running this generator:
    ``asyncio.CancelledError`` is raised at the ``await`` it is paused on (or the
    generator is closed at its ``yield``). Either way the ``finally`` below runs.
    """
    stats = stats if stats is not None else StreamStats()
    stats.started += 1
    outcome = "cancelled"  # unless we reach the end or cut on purpose
    try:
        for index, event in enumerate(events):
            if index == pacing.cut_after:
                outcome = "cut"
                raise InjectedStreamCut(f"stream cut after {index} events")
            delay = pacing.ttft_s if index == 0 else pacing.chunk_delay_s
            if delay:
                await sleep(delay)
            yield event
            stats.events += 1
        outcome = "completed"
    finally:
        # Never catch CancelledError just to swallow it: the task must still end as
        # cancelled. Counting in `finally` observes it without interfering.
        setattr(stats, outcome, getattr(stats, outcome) + 1)
