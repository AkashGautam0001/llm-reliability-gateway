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


class FakeProvider:
    """Records each call; returns ``result`` or raises ``error``."""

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
        self.delay_s = delay_s
        self._name = name
        self.calls: list[tuple[ChatRequest, str]] = []

    @property
    def name(self) -> str:
        return self._name

    async def complete(self, request: ChatRequest, *, model: str) -> ChatResult:
        self.calls.append((request, model))
        if self.delay_s:
            await asyncio.sleep(self.delay_s)
        if self.error is not None:
            raise self.error
        return self.result

    def stream(self, request: ChatRequest, *, model: str) -> AsyncIterator[ChatChunk]:
        raise NotImplementedError
