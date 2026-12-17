"""Streams and the cache: a result replayed as chunks and recorded back is the same
result, and only a finished stream records to one."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from gateway.cache.replay import MAX_PIECE_CHARS, StreamRecorder, replay_chunks, text_pieces
from gateway.domain import ChatChunk, ChatResult, FinishReason, ToolCall, ToolCallDelta, Usage

USAGE = Usage(7, 5, cached_input_tokens=3)


@given(st.text())
def test_pieces_join_back_exactly(text: str) -> None:
    pieces = text_pieces(text)

    assert "".join(pieces) == text
    assert all(0 < len(piece) <= MAX_PIECE_CHARS for piece in pieces)


def test_pieces_are_words_with_the_space_before_them() -> None:
    assert text_pieces("Hello  big world.\n") == ["Hello", "  big", " world.", "\n"]
    assert text_pieces("x" * 40) == ["x" * 16, "x" * 16, "x" * 8]
    assert text_pieces("") == []


def record(chunks: list[ChatChunk], model: str = "m") -> ChatResult | None:
    recorder = StreamRecorder()
    for chunk in chunks:
        recorder.observe(chunk)
    return recorder.result(model)


@pytest.mark.parametrize(
    "result",
    [
        ChatResult(
            model="m", content="The answer is 4.", finish_reason=FinishReason.STOP, usage=USAGE
        ),
        ChatResult(
            model="m",
            content=None,
            finish_reason=FinishReason.TOOL_CALLS,
            usage=USAGE,
            tool_calls=(
                ToolCall("call_1", "lookup", '{"query": "weather in a long place name"}'),
                ToolCall("call_2", "noop", ""),
            ),
        ),
        ChatResult(
            model="m",
            content=None,
            finish_reason=FinishReason.STOP,
            usage=USAGE,
            refusal="I can't help with that.",
        ),
        ChatResult(model="m", content="Cut", finish_reason=FinishReason.LENGTH, usage=USAGE),
    ],
    ids=["text", "tool-calls", "refusal", "length"],
)
def test_replay_then_record_is_the_same_result(result: ChatResult) -> None:
    assert record(list(replay_chunks(result))) == result


def test_replay_ends_with_finish_then_usage() -> None:
    result = ChatResult(model="m", content="Hi there", finish_reason=FinishReason.STOP, usage=USAGE)

    chunks = list(replay_chunks(result))

    assert [c.content for c in chunks[:-2]] == ["Hi", " there"]
    assert chunks[-2] == ChatChunk(finish_reason=FinishReason.STOP)
    assert chunks[-1] == ChatChunk(usage=USAGE)


def test_tool_call_ids_and_names_come_before_their_arguments() -> None:
    call = ToolCall("call_1", "f", "a" * 20)
    result = ChatResult(
        model="m",
        content=None,
        finish_reason=FinishReason.TOOL_CALLS,
        usage=USAGE,
        tool_calls=(call,),
    )

    deltas = [d for chunk in replay_chunks(result) for d in chunk.tool_calls]

    assert deltas == [
        ToolCallDelta(index=0, id="call_1", name="f"),
        ToolCallDelta(index=0, arguments="a" * 16),
        ToolCallDelta(index=0, arguments="a" * 4),
    ]


def test_recording_merges_interleaved_tool_calls_by_index() -> None:
    chunks = [
        ChatChunk(tool_calls=(ToolCallDelta(index=1, id="b", name="g"),)),
        ChatChunk(tool_calls=(ToolCallDelta(index=0, id="a", name="f", arguments="{"),)),
        ChatChunk(tool_calls=(ToolCallDelta(index=1, arguments="[]"),)),
        ChatChunk(tool_calls=(ToolCallDelta(index=0, arguments="}"),)),
        ChatChunk(finish_reason=FinishReason.TOOL_CALLS, usage=USAGE),
    ]

    result = record(chunks)

    assert result is not None
    assert result.tool_calls == (ToolCall("a", "f", "{}"), ToolCall("b", "g", "[]"))


@pytest.mark.parametrize(
    "chunks",
    [
        [ChatChunk(content="Hel")],
        [ChatChunk(content="Hello"), ChatChunk(usage=USAGE)],
        [ChatChunk(content="Hello"), ChatChunk(finish_reason=FinishReason.STOP)],
        [],
    ],
    ids=["cut", "no-finish", "no-usage", "empty"],
)
def test_an_unfinished_stream_records_nothing(chunks: list[ChatChunk]) -> None:
    assert record(chunks) is None
