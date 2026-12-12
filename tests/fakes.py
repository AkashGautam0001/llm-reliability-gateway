"""Test doubles shared across test modules (importable as ``tests.fakes``)."""

import asyncio
from collections.abc import AsyncIterator

from gateway.domain import (
    ChatChunk,
    ChatRequest,
    ChatResult,
    FinishReason,
    ProviderError,
    Usage,
)
from gateway.providers import CallTimeouts

DEFAULT_CHUNKS: tuple[ChatChunk | ProviderError, ...] = (
    ChatChunk(content="Hello"),
    ChatChunk(content=" from the fake."),
    ChatChunk(finish_reason=FinishReason.STOP),
    ChatChunk(usage=Usage(5, 4)),
)


class FakeProvider:
    """Records each call; returns ``result`` or raises ``error``.

    ``stream()`` yields ``chunks`` in order; a ``ProviderError`` among them is raised at
    that point (before the first chunk, or mid-stream). ``closed`` counts streams that
    were closed, whether they finished or were abandoned.
    """

    def __init__(
        self,
        result: ChatResult | None = None,
        error: ProviderError | None = None,
        *,
        name: str = "fake",
        delay_s: float = 0,
    ) -> None:
        self.result = result or ChatResult(
            model="mock-small-v1",
            content="Hello from the fake.",
            finish_reason=FinishReason.STOP,
            usage=Usage(5, 4),
        )
        self.error = error
        self.chunks: tuple[ChatChunk | ProviderError, ...] = DEFAULT_CHUNKS
        self.closed = 0
        self.delay_s = delay_s
        self._name = name
        self.calls: list[tuple[ChatRequest, str]] = []
        self.timeouts: list[CallTimeouts | None] = []  # per call, as the gateway passed them

    @property
    def name(self) -> str:
        return self._name

    async def complete(
        self, request: ChatRequest, *, model: str, timeouts: CallTimeouts | None = None
    ) -> ChatResult:
        self.calls.append((request, model))
        self.timeouts.append(timeouts)
        if self.delay_s:
            await asyncio.sleep(self.delay_s)
        if self.error is not None:
            raise self.error
        return self.result

    async def stream(
        self, request: ChatRequest, *, model: str, timeouts: CallTimeouts | None = None
    ) -> AsyncIterator[ChatChunk]:
        self.calls.append((request, model))
        self.timeouts.append(timeouts)
        try:
            for item in self.chunks:
                if self.delay_s:
                    await asyncio.sleep(self.delay_s)
                if isinstance(item, ProviderError):
                    raise item
                yield item
        finally:
            self.closed += 1


class FakeClock:
    """A ``Clock`` whose time moves only when a test calls ``advance``.

    Starts at an arbitrary non-zero time, like the real monotonic clock, so no code can
    get away with assuming the clock starts at 0.
    """

    def __init__(self, start: float = 1_000.0) -> None:
        self.now = start

    def monotonic(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        if seconds < 0:
            msg = "a monotonic clock never goes backwards"
            raise ValueError(msg)
        self.now += seconds
