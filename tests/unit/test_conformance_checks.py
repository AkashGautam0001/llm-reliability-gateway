"""The conformance checkers catch what they claim to catch.

A checker that never fails proves nothing, so each rule is broken here on purpose,
starting from a valid stream, and must be reported by name.
"""

import json
import re
from collections.abc import AsyncIterator, Callable
from typing import Any

import pytest

from gateway.domain import (
    ChatChunk,
    ErrorCategory,
    FinishReason,
    ProviderError,
    ToolCallDelta,
    Usage,
)
from tests.conformance import check_chunks, check_stream, collect

# --- the wire ---------------------------------------------------------------------------------

Chunk = dict[str, Any]


def chunk(delta: dict[str, Any] | None = None, finish: str | None = None, **extra: Any) -> Chunk:
    out: Chunk = {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "m",
        "choices": []
        if delta is None
        else [{"index": 0, "delta": delta, "finish_reason": finish, "logprobs": None}],
        "usage": None,
    }
    out.update(extra)
    return out


def valid() -> list[Chunk]:
    """What the gateway sends for a tool call, with include_usage."""
    return [
        chunk({"role": "assistant", "content": "Let me check."}),
        chunk({"tool_calls": [{"index": 0, "id": "c1", "type": "function",
                               "function": {"name": "f", "arguments": ""}}]}),
        chunk({"tool_calls": [{"index": 0, "function": {"arguments": '{"a": 1}'}}]}),
        chunk({}, finish="tool_calls"),
        chunk(usage={"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}),
    ]  # fmt: skip


def sse(chunks: list[Chunk], end: str = "[DONE]") -> str:
    return "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + f"data: {end}\n\n"


def test_a_valid_stream_passes_and_is_reassembled() -> None:
    answer = check_stream(sse(valid()), include_usage=True)

    assert answer.content == "Let me check."
    assert answer.tool_calls == {0: {"id": "c1", "name": "f", "arguments": '{"a": 1}'}}
    assert answer.finish_reason == "tool_calls"
    assert answer.usage == {"prompt_tokens": 3, "completion_tokens": 2}
    assert answer.error is None


def test_a_failed_stream_passes_with_its_error() -> None:
    error = json.dumps({"error": {"message": "m", "type": "t", "code": "c", "param": None}})

    answer = check_stream(sse(valid()[:2], end=error), include_usage=True)

    assert answer.error is not None
    assert answer.error["code"] == "c"


def edit(change: Callable[[list[Chunk]], None]) -> list[Chunk]:
    chunks = valid()
    change(chunks)
    return chunks


def drop_usage_key(chunks: list[Chunk]) -> None:
    for c in chunks:
        del c["usage"]


BROKEN_WIRE: list[tuple[str, str, str]] = [
    ("no-final-blank-line", sse(valid()).removesuffix("\n"), "end with a blank line"),
    ("two-lines-in-an-event", sse(valid()).replace("data: [DONE]", "event: x\ndata: [DONE]"),
     "not one data line"),
    ("no-done", sse(valid(), end=json.dumps({"other": 1})), "neither [DONE] nor an error"),
    ("bad-error-event", sse(valid(), end=json.dumps({"error": {"message": "m"}})), "'message'"),
    ("done-twice", sse(valid()).replace("data: {", "data: [DONE]\n\ndata: {", 1),
     "[DONE] before the end"),
    ("empty", "data: [DONE]\n\n", "at least one chunk"),
    ("wrong-object", sse(edit(lambda c: c[1].update(object="chat.completion"))),
     "chat.completion.chunk"),
    ("id-changes", sse(edit(lambda c: c[2].update(id="chatcmpl-2"))), "changes id"),
    ("no-role", sse(edit(lambda c: c[0]["choices"][0]["delta"].pop("role"))), "role None"),
    ("second-role", sse(edit(lambda c: c[3]["choices"][0]["delta"].update(role="assistant"))),
     "chunk 3 has role 'assistant'"),
    ("text-after-finish", sse([*valid()[:4], chunk({"content": "late"}), valid()[4]]),
     "after the finish"),
    ("finishes-twice", sse(edit(lambda c: c.insert(4, chunk({}, finish="stop")))),
     "finishes a second time"),
    ("unknown-finish", sse(edit(lambda c: c[3]["choices"][0].update(finish_reason="done"))),
     "done"),
    ("no-finish", sse(edit(lambda c: c[3]["choices"][0].update(finish_reason=None))),
     "has a finish reason"),
    ("choice-and-usage", sse(edit(lambda c: c[3].update(usage=c[4]["usage"]))),
     "has choices and usage"),
    ("no-choice-no-usage", sse(edit(lambda c: c[4].update(usage=None))),
     "no choice and no usage"),
    ("usage-key-missing", sse(edit(lambda c: c[1].pop("usage"))), "has no usage key"),
    ("totals-wrong", sse(edit(lambda c: c[4]["usage"].update(total_tokens=9))), "total_tokens"),
    ("tool-skips-index", sse(edit(lambda c: c[1]["choices"][0]["delta"]["tool_calls"][0]
                                  .update(index=1))),
     "tool call 1 before 0"),
    ("tool-without-name", sse(edit(lambda c: c[1]["choices"][0]["delta"]["tool_calls"][0]
                                   .update(function={"arguments": ""}))),
     "starts without id and name"),
    ("tool-starts-twice", sse(edit(lambda c: c[2]["choices"][0]["delta"]["tool_calls"][0]
                                   .update(id="c2", type="function"))),
     "starts twice"),
    ("tool-type-missing", sse(edit(lambda c: c[1]["choices"][0]["delta"]["tool_calls"][0]
                                   .pop("type"))),
     "chunk 1"),
    ("tool-arguments-not-json", sse(edit(lambda c: c[2]["choices"][0]["delta"]["tool_calls"][0]
                                         ["function"].update(arguments="{oops"))),
     "arguments are not JSON"),
    ("tool-calls-finish-without-calls", sse([chunk({"role": "assistant", "content": "x"}),
                                             chunk({}, finish="tool_calls")]),
     "no tool call"),
]  # fmt: skip


@pytest.mark.parametrize(("raw", "rule"), [(r, m) for _, r, m in BROKEN_WIRE],
                         ids=[name for name, _, _ in BROKEN_WIRE])  # fmt: skip
def test_broken_wire_streams_are_caught(raw: str, rule: str) -> None:
    with pytest.raises(AssertionError, match=re.escape(rule)):
        check_stream(raw, include_usage=True)


def test_usage_nobody_asked_for_is_caught() -> None:
    with pytest.raises(AssertionError, match="usage nobody asked for"):
        check_stream(sse(valid()), include_usage=False)


def test_usage_in_a_failed_stream_is_caught() -> None:
    error = json.dumps({"error": {"message": "m", "type": "t", "code": "c"}})

    with pytest.raises(AssertionError, match="failed stream reports no usage"):
        check_stream(sse(valid(), end=error), include_usage=True)


def test_usage_not_last_is_caught() -> None:
    chunks = valid()
    chunks.append(chunks[4])

    with pytest.raises(AssertionError, match="usage must come once, last"):
        check_stream(sse(chunks), include_usage=True)


def test_without_usage_the_key_is_absent() -> None:
    chunks = valid()[:4]
    drop_usage_key(chunks)

    assert check_stream(sse(chunks), include_usage=False).usage is None


# --- the adapter layer ------------------------------------------------------------------------

TOOL = ToolCallDelta(index=0, id="c1", name="f", arguments="")
DONE = (ChatChunk(finish_reason=FinishReason.STOP), ChatChunk(usage=Usage(3, 2)))

BROKEN_CHUNKS: list[tuple[str, tuple[ChatChunk, ...], str]] = [
    ("empty-chunk", (ChatChunk(), *DONE), "chunk 0 is empty"),
    ("said-after-finish", (DONE[0], ChatChunk(content="late"), DONE[1]), "after the finish"),
    ("no-finish", (ChatChunk(content="x"), DONE[1]), "one finish reason, got 0"),
    ("two-finishes", (DONE[0], *DONE), "one finish reason, got 2"),
    ("usage-not-last", (DONE[1], DONE[0]), "usage must come once, last"),
    ("usage-with-finish", (ChatChunk(finish_reason=FinishReason.STOP, usage=Usage(1, 1)),),
     "a chunk of its own"),
    ("tool-skips-index", (ChatChunk(tool_calls=(ToolCallDelta(index=1, id="c", name="f"),)),
                          *DONE), "tool call 1 before 0"),
    ("tool-without-id", (ChatChunk(tool_calls=(ToolCallDelta(index=0, name="f"),)), *DONE),
     "starts without id and name"),
    ("tool-starts-twice", (ChatChunk(tool_calls=(TOOL,)), ChatChunk(tool_calls=(TOOL,)), *DONE),
     "starts twice"),
]  # fmt: skip


@pytest.mark.parametrize(("chunks", "rule"), [(c, m) for _, c, m in BROKEN_CHUNKS],
                         ids=[name for name, _, _ in BROKEN_CHUNKS])  # fmt: skip
def test_broken_adapter_streams_are_caught(chunks: tuple[ChatChunk, ...], rule: str) -> None:
    with pytest.raises(AssertionError, match=rule):
        check_chunks(list(chunks))


def test_a_failed_adapter_stream_reports_no_usage() -> None:
    with pytest.raises(AssertionError, match="failed stream reports no usage"):
        check_chunks([ChatChunk(content="x"), DONE[1]], complete=False)


def test_a_valid_adapter_stream() -> None:
    answer = check_chunks(
        [ChatChunk(tool_calls=(TOOL,)), ChatChunk(finish_reason=FinishReason.TOOL_CALLS), DONE[1]]
    )

    assert answer.tool_calls == {0: {"id": "c1", "name": "f", "arguments": ""}}
    assert (answer.finish_reason, answer.usage) == (
        "tool_calls",
        {"prompt_tokens": 3, "completion_tokens": 2},
    )


# --- collect() ----------------------------------------------------------------------------------


async def test_collect_returns_the_error_and_sees_the_stream_closed() -> None:
    async def failing() -> AsyncIterator[ChatChunk]:
        yield ChatChunk(content="x")
        raise ProviderError(ErrorCategory.SERVER, "boom", provider="p")

    chunks, error = await collect(failing())

    assert chunks == [ChatChunk(content="x")]
    assert error is not None
    assert error.message == "boom"
