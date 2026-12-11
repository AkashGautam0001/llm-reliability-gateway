"""What a streamed chat completion must look like: reusable checks.

Two layers, two checkers:

* ``check_chunks``: the ``ChatChunk``s an *adapter* yields. Every adapter must give the
  rest of the gateway the same shape, whatever its provider sends.
* ``check_stream``: the SSE body the *gateway* sends, against OpenAI's
  ``chat.completion.chunk`` contract, which is what every OpenAI client parses.

Each check fails with an ``AssertionError`` naming the rule that was broken. Both return
what the stream said (the reassembled answer), so a test can check the content too.
"""

import inspect
import json
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

import httpx2

from gateway.domain import ChatChunk, ProviderError

FINISH_REASONS = {"stop", "length", "tool_calls", "content_filter"}


@dataclass
class Answer:
    """A stream reassembled, the way a client would."""

    content: str = ""
    refusal: str = ""
    # By tool-call index: {"id", "name", "arguments"}.
    tool_calls: dict[int, dict[str, str]] = field(default_factory=dict)
    finish_reason: str | None = None
    usage: dict[str, int] | None = None
    error: dict[str, Any] | None = None  # the error event's "error" object, if it ended so


# --- helpers that drive async code ------------------------------------------------------------


async def collect(chunks: AsyncIterator[ChatChunk]) -> tuple[list[ChatChunk], ProviderError | None]:
    """Everything an adapter's stream yields, and the error it ended with (if any).

    Also checks the generator really finished: one left suspended would still hold its
    upstream connection open.
    """
    received: list[ChatChunk] = []
    error = None
    try:
        async for chunk in chunks:
            received.append(chunk)
    except ProviderError as exc:
        error = exc
    if inspect.isasyncgen(chunks):
        assert inspect.getasyncgenstate(chunks) == inspect.AGEN_CLOSED, "the stream is not closed"
    return received, error


async def stream_body(client: httpx2.AsyncClient, body: dict[str, Any]) -> str:
    """POST a streaming request to the gateway and return the raw SSE body, read as a
    real client reads it: as it arrives."""
    async with client.stream("POST", "/v1/chat/completions", json=body) as response:
        assert response.status_code == 200, await response.aread()
        assert response.headers["content-type"].startswith("text/event-stream")
        return "".join([text async for text in response.aiter_text()])


# --- the adapter layer ------------------------------------------------------------------------


def check_chunks(chunks: list[ChatChunk], *, complete: bool = True) -> Answer:
    """The rules for an adapter's ``ChatChunk``s.

    A complete stream has exactly one finish reason, then at most one usage chunk, last;
    nothing is said after the finish. Every chunk carries something. Tool calls are
    numbered 0, 1, 2... in order of appearance, and each starts with its id and name.
    ``complete=False`` is for a stream that failed: what it did send must still follow the
    rules, but it has no ending.
    """
    answer = Answer()
    usages = [i for i, chunk in enumerate(chunks) if chunk.usage is not None]
    finishes = [i for i, chunk in enumerate(chunks) if chunk.finish_reason is not None]
    for i, chunk in enumerate(chunks):
        said = chunk.content is not None or chunk.refusal is not None or bool(chunk.tool_calls)
        assert said or chunk.finish_reason is not None or chunk.usage is not None, (
            f"chunk {i} is empty"
        )
        if said and finishes:
            assert i < finishes[0], f"chunk {i} says something after the finish reason"
        answer.content += chunk.content or ""
        answer.refusal += chunk.refusal or ""
        for delta in chunk.tool_calls:
            _add_tool_delta(answer, delta.index, delta.id, delta.name, delta.arguments, where=i)
    if complete:
        assert len(finishes) == 1, f"expected one finish reason, got {len(finishes)}"
        # Usage is optional (some providers ignore the request for it); if sent, it
        # comes once, last, after the finish reason, in a chunk of its own.
        assert usages in ([], [len(chunks) - 1]), f"usage must come once, last (got at {usages})"
        if usages:
            assert chunks[usages[0]].finish_reason is None, "usage comes in a chunk of its own"
            assert finishes[0] < usages[0], "usage must come after the finish reason"
    else:
        assert not usages, "a failed stream reports no usage"
    if finishes:
        finish = chunks[finishes[0]].finish_reason
        assert finish is not None
        answer.finish_reason = finish.value
    if usages:
        usage = chunks[usages[0]].usage
        assert usage is not None
        answer.usage = {
            "prompt_tokens": usage.input_tokens,
            "completion_tokens": usage.output_tokens,
        }
    _check_tool_calls_finish(answer)
    return answer


# --- the wire ---------------------------------------------------------------------------------


def check_stream(raw: str, *, include_usage: bool) -> Answer:
    """The rules for the SSE body a client receives (OpenAI's streaming contract).

    * framing: ``data: <payload>`` and a blank line per event;
    * the end: ``data: [DONE]`` after a complete answer; after a failure, one error event
      and no ``[DONE]`` (so no client takes a cut-off answer for a whole one);
    * every chunk is a ``chat.completion.chunk`` with the same id, created and model;
    * the first chunk, and only it, has ``role: "assistant"``;
    * one choice (index 0) per chunk, except the usage chunk, which has none;
    * exactly one finish reason, and nothing said after it;
    * with ``include_usage``: a ``usage`` key on every chunk, null except in a last,
      choice-less chunk whose totals add up (if the provider reported usage). Without:
      no ``usage`` key at all;
    * tool calls numbered 0, 1, 2..., each starting with id, type and name.
    """
    assert raw.endswith("\n\n"), "the body must end with a blank line"
    blocks = raw.removesuffix("\n\n").split("\n\n")
    for block in blocks:
        assert block.startswith("data: ") and "\n" not in block, f"not one data line: {block!r}"
    payloads = [block.removeprefix("data: ") for block in blocks]

    answer = Answer()
    if payloads[-1] == "[DONE]":
        payloads.pop()
    else:
        event = json.loads(payloads.pop())
        assert set(event) == {"error"}, f"the stream ends with neither [DONE] nor an error: {event}"
        assert {"message", "type", "code"} <= set(event["error"]), event["error"]
        answer.error = event["error"]
    assert "[DONE]" not in payloads, "[DONE] before the end"
    chunks = [json.loads(payload) for payload in payloads]
    assert chunks or answer.error is not None, "a complete stream has at least one chunk"

    for i, chunk in enumerate(chunks):
        assert chunk["object"] == "chat.completion.chunk", (
            f"chunk {i} is not a chat.completion.chunk"
        )
        same = (chunk["id"], chunk["created"], chunk["model"])
        first = (chunks[0]["id"], chunks[0]["created"], chunks[0]["model"])
        assert same == first, f"chunk {i} changes id, created or model"
        if include_usage:
            assert "usage" in chunk, f"chunk {i} has no usage key"
        else:
            assert "usage" not in chunk, f"chunk {i} has usage nobody asked for"
        if not chunk["choices"]:
            assert chunk.get("usage") is not None, f"chunk {i} has no choice and no usage"
            continue
        assert chunk.get("usage") is None, f"chunk {i} has choices and usage"
        (choice,) = chunk["choices"]
        assert choice["index"] == 0, chunk
        delta = choice["delta"]
        role = delta.get("role")
        assert role == ("assistant" if i == 0 else None), f"chunk {i} has role {role!r}"
        said = bool(delta.get("content") or delta.get("refusal") or delta.get("tool_calls"))
        if said:
            assert answer.finish_reason is None, f"chunk {i} says something after the finish"
        answer.content += delta.get("content") or ""
        answer.refusal += delta.get("refusal") or ""
        for call in delta.get("tool_calls") or []:
            function = call.get("function") or {}
            starts = call.get("id") is not None
            assert call.get("type") == ("function" if starts else None), f"chunk {i}: {call}"
            _add_tool_delta(
                answer,
                call["index"],
                call.get("id"),
                function.get("name"),
                function.get("arguments"),
                where=i,
            )
        if choice["finish_reason"] is not None:
            assert answer.finish_reason is None, f"chunk {i} finishes a second time"
            assert choice["finish_reason"] in FINISH_REASONS, choice["finish_reason"]
            answer.finish_reason = choice["finish_reason"]

    usage_at = [i for i, chunk in enumerate(chunks) if chunk.get("usage") is not None]
    if answer.error is not None:
        assert not usage_at, "a failed stream reports no usage"
        return answer
    assert answer.finish_reason is not None, "a complete stream has a finish reason"
    # Missing only if the provider didn't report it (the gateway can't invent it).
    assert usage_at in ([], [len(chunks) - 1]), f"usage must come once, last (got at {usage_at})"
    if usage_at:
        usage = chunks[-1]["usage"]
        assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"], usage
        answer.usage = {key: usage[key] for key in ("prompt_tokens", "completion_tokens")}
    _check_tool_calls_finish(answer)
    return answer


# --- shared rules -----------------------------------------------------------------------------


def _add_tool_delta(
    answer: Answer,
    index: int,
    id_: str | None,
    name: str | None,
    arguments: str | None,
    *,
    where: int,
) -> None:
    if index not in answer.tool_calls:
        assert index == len(answer.tool_calls), (
            f"chunk {where}: tool call {index} before {len(answer.tool_calls)}"
        )
        assert id_ and name, f"chunk {where}: tool call {index} starts without id and name"
        answer.tool_calls[index] = {"id": id_, "name": name, "arguments": ""}
    else:
        assert id_ is None and name is None, f"chunk {where}: tool call {index} starts twice"
    answer.tool_calls[index]["arguments"] += arguments or ""


def _check_tool_calls_finish(answer: Answer) -> None:
    if answer.finish_reason == "tool_calls":
        assert answer.tool_calls, "finish_reason tool_calls, but no tool call"
        for index, call in answer.tool_calls.items():
            try:
                json.loads(call["arguments"] or "{}")
            except ValueError:
                raise AssertionError(f"tool call {index}: arguments are not JSON") from None
