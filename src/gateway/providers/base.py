"""The contract every provider adapter meets.

A ``typing.Protocol``, not an abstract base class: an adapter doesn't inherit from
anything, it just has the right attributes and methods, and mypy checks that wherever an
adapter is used as a ``Provider``. Test fakes need no base class either.
"""

from collections.abc import AsyncIterator
from typing import Protocol

from gateway.domain import ChatChunk, ChatRequest, ChatResult


class MissingAPIKeyError(ValueError):
    """A real provider's adapter was built without its API key (a startup error)."""


class Provider(Protocol):
    @property
    def name(self) -> str:
        """A stable id such as ``"openai"``, used in logs, metrics and headers."""
        ...

    async def complete(self, request: ChatRequest, *, model: str) -> ChatResult:
        """Run one non-streamed call with the provider's ``model``.

        Raises ``ProviderError`` for every failure; no other exception may escape.
        """
        ...

    def stream(self, request: ChatRequest, *, model: str) -> AsyncIterator[ChatChunk]:
        """Run one streamed call, yielding chunks as they arrive.

        Declared as a plain ``def`` returning ``AsyncIterator``: that is the type of an
        ``async def`` that ``yield``s. (``async def stream(...) -> AsyncIterator`` here would
        mean a coroutine that *returns* an iterator, which adapters are not.)
        Raises ``ProviderError``, before the first chunk or between chunks.
        """
        ...
