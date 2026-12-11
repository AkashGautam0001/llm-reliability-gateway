"""Reading Server-Sent Events from an upstream response.

The format (WHATWG HTML, "server-sent events") is line based:

    event: message_start        <- optional event name (Anthropic uses these)
    data: {"some": "json"}      <- one or more data lines; joined with "\n"
                                <- a blank line ends the event
    : a comment                 <- ignored (servers send these as keep-alives)

OpenAI sends only ``data:`` lines and ends with ``data: [DONE]``; Anthropic names every
event. One parser serves both.
"""

from collections.abc import AsyncIterable, AsyncIterator
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class SSEEvent:
    data: str
    event: str = "message"  # the spec's default name


async def iter_sse_events(lines: AsyncIterable[str]) -> AsyncIterator[SSEEvent]:
    """The events in a stream of lines (as from ``httpx2.Response.aiter_lines()``)."""
    event = ""
    data: list[str] = []
    async for line in lines:
        if not line:
            if data:  # an event without data is not dispatched
                yield SSEEvent(data="\n".join(data), event=event or "message")
            event, data = "", []
            continue
        if line.startswith(":"):
            continue
        name, _, value = line.partition(":")
        value = value.removeprefix(" ")  # only one leading space is part of the syntax
        if name == "data":
            data.append(value)
        elif name == "event":
            event = value
        # "id" and "retry" are for browsers reconnecting; a proxy has no use for them.
    # Data still pending here was never terminated by a blank line: the stream ended in
    # the middle of an event (a cut connection). As the spec says, it is discarded, never
    # passed on half-received.
