"""Server-Sent Events encoding.

Each event is ``data: <payload>`` followed by a blank line. OpenAI-style streams end
with the literal payload ``[DONE]`` instead of JSON.
"""

from collections.abc import AsyncIterator, Iterable

from pydantic import BaseModel

DONE = "[DONE]"


def encode_event(data: str) -> bytes:
    return f"data: {data}\n\n".encode()


async def sse_stream(chunks: Iterable[BaseModel], *, with_usage: bool) -> AsyncIterator[bytes]:
    """Turn chunk models into SSE bytes, ending with ``data: [DONE]``.

    An async generator: the server pulls one event at a time and sends it right away,
    instead of building the whole body first. T11 will pause between events here.
    """
    for chunk in chunks:
        # OpenAI sends "usage": null on every chunk when usage was requested, and omits
        # the key when it wasn't.
        exclude = None if with_usage else {"usage"}
        yield encode_event(chunk.model_dump_json(exclude=exclude))
    yield encode_event(DONE)
