"""Streams and the cache: record a stream into one result, and replay a result as a stream.

A streamed and a plain request share cache entries (the key ignores ``stream``), so what
is stored is always a whole ``ChatResult``. A streamed miss is recorded chunk by chunk as
it is relayed, and stored only if it finished: a finish reason, and the provider's own
usage. A stream cut short, by an error or a client that left, is never stored.

A hit for a streaming client is replayed as the provider would have sent it: the text in
word-sized pieces, each tool call's id and name before its arguments in fragments, then
the finish reason, then the usage. It goes through the same SSE encoder as a live stream,
so the client sees the same events.
"""

import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Final

from gateway.domain import ChatChunk, ChatResult, FinishReason, ToolCall, ToolCallDelta, Usage

# Longest piece a replayed text or arguments fragment is cut into: providers send about a
# token per chunk, and a long word, or text without spaces, still arrives in pieces.
MAX_PIECE_CHARS: Final = 16
# A word with the whitespace before it (" world", as tokenizers split it), or the
# whitespace left at the very end.
_WORD = re.compile(r"\s*\S+|\s+\Z")


def text_pieces(text: str, max_chars: int = MAX_PIECE_CHARS) -> list[str]:
    """``text`` in word-sized pieces of at most ``max_chars``. They join back to ``text``
    exactly, whitespace included."""
    pieces: list[str] = []
    for word in _WORD.findall(text):
        pieces.extend(word[i : i + max_chars] for i in range(0, len(word), max_chars))
    return pieces


def replay_chunks(result: ChatResult) -> Iterator[ChatChunk]:
    """``result`` as the chunks of a stream that produced it."""
    for piece in text_pieces(result.content or ""):
        yield ChatChunk(content=piece)
    for piece in text_pieces(result.refusal or ""):
        yield ChatChunk(refusal=piece)
    for index, call in enumerate(result.tool_calls):
        yield ChatChunk(tool_calls=(ToolCallDelta(index=index, id=call.id, name=call.name),))
        for i in range(0, len(call.arguments), MAX_PIECE_CHARS):
            fragment = call.arguments[i : i + MAX_PIECE_CHARS]
            yield ChatChunk(tool_calls=(ToolCallDelta(index=index, arguments=fragment),))
    yield ChatChunk(finish_reason=result.finish_reason)
    yield ChatChunk(usage=result.usage)


@dataclass(slots=True)
class _ToolCallParts:
    id: str = ""
    name: str = ""
    arguments: list[str] = field(default_factory=list)


@dataclass(slots=True)
class StreamRecorder:
    """Collects a stream's chunks into the ``ChatResult`` they add up to."""

    content: list[str] = field(default_factory=list)
    refusal: list[str] = field(default_factory=list)
    tool_calls: dict[int, _ToolCallParts] = field(default_factory=dict)
    finish_reason: FinishReason | None = None
    usage: Usage | None = None

    def observe(self, chunk: ChatChunk) -> None:
        if chunk.content is not None:
            self.content.append(chunk.content)
        if chunk.refusal is not None:
            self.refusal.append(chunk.refusal)
        for delta in chunk.tool_calls:
            parts = self.tool_calls.setdefault(delta.index, _ToolCallParts())
            if delta.id is not None:
                parts.id = delta.id
            if delta.name is not None:
                parts.name = delta.name
            if delta.arguments is not None:
                parts.arguments.append(delta.arguments)
        if chunk.finish_reason is not None:
            self.finish_reason = chunk.finish_reason
        if chunk.usage is not None:
            self.usage = chunk.usage

    def result(self, model: str) -> ChatResult | None:
        """The whole answer, or None if the stream didn't finish: no finish reason, or no
        usage from the provider (an estimate is no basis for an answer reused later)."""
        if self.finish_reason is None or self.usage is None:
            return None
        calls = tuple(
            ToolCall(parts.id, parts.name, "".join(parts.arguments))
            for _, parts in sorted(self.tool_calls.items())
        )
        return ChatResult(
            model=model,
            content="".join(self.content) if self.content else None,
            finish_reason=self.finish_reason,
            usage=self.usage,
            tool_calls=calls,
            refusal="".join(self.refusal) if self.refusal else None,
        )
