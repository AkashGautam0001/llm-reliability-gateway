"""The contract every provider adapter meets.

A ``typing.Protocol``, not an abstract base class: an adapter doesn't inherit from
anything, it just has the right attributes and methods, and mypy checks that wherever an
adapter is used as a ``Provider``. Test fakes need no base class either.
"""

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Protocol

from gateway.domain import ChatChunk, ChatRequest, ChatResult


class MissingAPIKeyError(ValueError):
    """A real provider's adapter was built without its API key (a startup error)."""


@dataclass(frozen=True, slots=True)
class CallTimeouts:
    """Socket-level limits for one upstream call, in seconds.

    The adapter turns them into its HTTP client's timeouts. They are the inner layer:
    the gateway also wraps each attempt in ``asyncio.timeout`` (first token, idle gap,
    total; see ``gateway.resilience.timeouts``), which these can only make fail sooner.
    """

    connect_s: float  # to open a connection, or to get one from the pool
    read_s: float  # the longest wait for any bytes: the response, or the next chunk


class Provider(Protocol):
    @property
    def name(self) -> str:
        """A stable id such as ``"openai"``, used in logs, metrics and headers."""
        ...

    async def complete(
        self, request: ChatRequest, *, model: str, timeouts: CallTimeouts | None = None
    ) -> ChatResult:
        """Run one non-streamed call with the provider's ``model``.

        ``timeouts`` are this attempt's socket limits; ``None`` means the adapter's
        configured defaults.

        Raises ``ProviderError`` for every failure; no other exception may escape.
        """
        ...

    def stream(
        self, request: ChatRequest, *, model: str, timeouts: CallTimeouts | None = None
    ) -> AsyncIterator[ChatChunk]:
        """Run one streamed call, yielding chunks as they arrive.

        Declared as a plain ``def`` returning ``AsyncIterator``: that is the type of an
        ``async def`` that ``yield``s. (``async def stream(...) -> AsyncIterator`` here would
        mean a coroutine that *returns* an iterator, which adapters are not.)
        Raises ``ProviderError``, before the first chunk or between chunks.
        """
        ...
