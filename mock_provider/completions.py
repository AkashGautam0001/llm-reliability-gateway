"""Deterministic completions: the same request always produces the same reply and usage."""

import hashlib

from mock_provider.schemas import (
    ChatCompletion,
    ChatCompletionRequest,
    Choice,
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


def complete(request: ChatCompletionRequest, *, created: int) -> ChatCompletion:
    words = reply_words(request)
    limit = request.token_limit()
    truncated = limit is not None and len(words) > limit
    if truncated:
        words = words[:limit]
    content = " ".join(words)

    prompt_tokens = sum(count_tokens(m.text()) for m in request.messages)
    completion_tokens = count_tokens(content)
    return ChatCompletion(
        id=completion_id(request),
        created=created,
        model=request.model,
        choices=[
            Choice(
                index=0,
                message=ResponseMessage(content=content),
                finish_reason="length" if truncated else "stop",
            )
        ],
        usage=Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
    )
