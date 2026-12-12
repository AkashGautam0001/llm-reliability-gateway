"""Domain types, provider errors, the Provider protocol, and the layering rule."""

import ast
import dataclasses
import json
from collections.abc import AsyncIterator
from pathlib import Path

import pytest

import gateway.domain
from gateway.domain import (
    ChatChunk,
    ChatRequest,
    ChatResult,
    ErrorCategory,
    FinishReason,
    ImagePart,
    Message,
    ProviderError,
    Role,
    TextPart,
    Usage,
)
from gateway.providers import CallTimeouts, Provider


def test_usage_total() -> None:
    assert Usage(input_tokens=12, output_tokens=30).total_tokens == 42


def test_message_text_skips_images() -> None:
    message = Message(
        role=Role.USER,
        content=(TextPart("look "), ImagePart("https://example.com/a.png"), TextPart("here")),
    )

    assert message.text == "look here"


def test_domain_objects_are_immutable() -> None:
    request = ChatRequest(model="fast", messages=(Message(role=Role.USER),))

    with pytest.raises(dataclasses.FrozenInstanceError):
        request.model = "smart"  # type: ignore[misc]
    # Collections are tuples, so the contents can't be changed in place either.
    assert isinstance(request.messages, tuple)
    assert isinstance(request.stop, tuple)


def test_defaults_are_not_shared_between_instances() -> None:
    a = ChatRequest(model="fast", messages=())
    b = ChatRequest(model="fast", messages=())

    assert a.metadata is not b.metadata


def test_equal_values_are_equal_objects() -> None:
    assert Usage(1, 2) == Usage(1, 2)
    assert hash(Usage(1, 2)) == hash(Usage(1, 2))


def test_enums_are_strings() -> None:
    assert str(Role.SYSTEM) == "system"
    assert json.dumps({"role": Role.SYSTEM}) == '{"role": "system"}'
    assert FinishReason("tool_calls") is FinishReason.TOOL_CALLS
    assert f"{ErrorCategory.RATE_LIMITED}" == "rate_limited"


def test_provider_error_carries_its_category() -> None:
    error = ProviderError(
        ErrorCategory.RATE_LIMITED,
        "slow down",
        provider="openai",
        status=429,
        retry_after_s=2.5,
    )

    assert isinstance(error, Exception)
    assert str(error) == "slow down"
    assert error.category is ErrorCategory.RATE_LIMITED
    assert (error.provider, error.status, error.retry_after_s) == ("openai", 429, 2.5)
    assert repr(error) == (
        "ProviderError('rate_limited', 'slow down', provider='openai', status=429)"
    )


def test_provider_error_defaults() -> None:
    error = ProviderError(ErrorCategory.TIMEOUT, "no answer", provider="mock")

    assert error.status is None
    assert error.retry_after_s is None


# --- the Provider protocol ------------------------------------------------------------------


class EchoProvider:
    """A provider that inherits nothing: it only has the right shape.

    ``uv run mypy tests/unit/test_domain.py`` checks it against Provider (see `use`).
    """

    @property
    def name(self) -> str:
        return "echo"

    async def complete(
        self, request: ChatRequest, *, model: str, timeouts: CallTimeouts | None = None
    ) -> ChatResult:
        text = request.messages[-1].text
        return ChatResult(
            model=model,
            content=text,
            finish_reason=FinishReason.STOP,
            usage=Usage(len(text), len(text)),
        )

    async def stream(
        self, request: ChatRequest, *, model: str, timeouts: CallTimeouts | None = None
    ) -> AsyncIterator[ChatChunk]:
        for word in request.messages[-1].text.split():
            yield ChatChunk(content=word)
        yield ChatChunk(finish_reason=FinishReason.STOP, usage=Usage(1, 2))


async def use(provider: Provider, request: ChatRequest) -> tuple[ChatResult, list[ChatChunk]]:
    result = await provider.complete(request, model="echo-1")
    chunks = [chunk async for chunk in provider.stream(request, model="echo-1")]
    return result, chunks


async def test_a_structural_provider_works_through_the_protocol() -> None:
    request = ChatRequest(
        model="fast", messages=(Message(role=Role.USER, content=(TextPart("hi there"),)),)
    )

    result, chunks = await use(EchoProvider(), request)

    assert result.content == "hi there"
    assert result.model == "echo-1"
    assert [c.content for c in chunks] == ["hi", "there", None]
    assert chunks[-1].finish_reason is FinishReason.STOP


# --- layering -----------------------------------------------------------------------------


def test_domain_imports_nothing_else_from_the_project() -> None:
    """domain/ sits at the bottom of the layers: everything may import it, it imports nobody."""
    package = Path(gateway.domain.__file__).parent
    offenders = []
    for path in package.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            elif isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            else:
                continue
            offenders += [
                f"{path.name}: {name}"
                for name in names
                if name.startswith("gateway") and not name.startswith("gateway.domain")
            ]

    assert offenders == []
