"""Deterministic completions: the same request always produces the same reply and usage."""

import hashlib
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Literal

from mock_provider.schemas import (
    ChatCompletion,
    ChatCompletionChunk,
    ChatCompletionRequest,
    Choice,
    ChunkChoice,
    ResponseMessage,
    Usage,
)


def count_tokens(text: str) -> int:
    """A stand-in tokenizer: one token per whitespace-separated word.

    Real tokenizers differ per model; tests only need counts that are predictable.
    """
    return len(text.split())


def completion_id(request: ChatCompletionRequest) -> str:
    digest = hashlib.sha256(request.model_dump_json().encode()).hexdigest()
    return f"chatcmpl-mock-{digest[:24]}"


def reply_words(request: ChatCompletionRequest) -> list[str]:
    """Echo the last user message, so tests can see what reached the provider."""
    last_user = next((m for m in reversed(request.messages) if m.role == "user"), None)
    echoed = last_user.text() if last_user is not None else ""
    return f"Mock reply to: {echoed}".split()


@dataclass(frozen=True)
class Reply:
    """Everything a response needs, computed once for both the plain and the streaming path."""

    words: list[str]
    finish_reason: Literal["stop", "length"]
    usage: Usage


def build_reply(request: ChatCompletionRequest) -> Reply:
    words = reply_words(request)
    limit = request.token_limit()
    truncated = limit is not None and len(words) > limit
    if truncated:
        words = words[:limit]

    prompt_tokens = sum(count_tokens(m.text()) for m in request.messages)
    completion_tokens = len(words)
    return Reply(
        words=words,
        finish_reason="length" if truncated else "stop",
        usage=Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
    )


def complete(request: ChatCompletionRequest, *, created: int) -> ChatCompletion:
    reply = build_reply(request)
    return ChatCompletion(
        id=completion_id(request),
        created=created,
        model=request.model,
        choices=[
            Choice(
                index=0,
                message=ResponseMessage(content=" ".join(reply.words)),
                finish_reason=reply.finish_reason,
            )
        ],
        usage=reply.usage,
    )


def stream_chunks(request: ChatCompletionRequest, *, created: int) -> Iterator[ChatCompletionChunk]:
    """The chunks of a streamed reply, in OpenAI's order.

    1. role: ``{"role": "assistant", "content": ""}``
    2. one chunk per word: ``{"content": " word"}``
    3. an empty delta carrying ``finish_reason``
    4. only if ``stream_options.include_usage``: ``choices: []`` plus ``usage``
    """
    reply = build_reply(request)
    with_usage = request.wants_stream_usage()
    id_ = completion_id(request)  # once: it hashes the whole request

    def chunk(
        delta: dict[str, str], finish_reason: Literal["stop", "length"] | None = None
    ) -> ChatCompletionChunk:
        return ChatCompletionChunk(
            id=id_,
            created=created,
            model=request.model,
            choices=[ChunkChoice(index=0, delta=delta, finish_reason=finish_reason)],
        )

    yield chunk({"role": "assistant", "content": ""})
    for i, word in enumerate(reply.words):
        yield chunk({"content": word if i == 0 else f" {word}"})
    yield chunk({}, finish_reason=reply.finish_reason)
    if with_usage:
        yield ChatCompletionChunk(
            id=id_,
            created=created,
            model=request.model,
            choices=[],
            usage=reply.usage,
        )
