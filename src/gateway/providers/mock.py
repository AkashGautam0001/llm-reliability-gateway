"""Adapter for our own mock provider (``mock_provider/``), which speaks OpenAI's format.

The first ``Provider`` implementation, against an upstream we can make fail on demand.
"""

from collections.abc import AsyncIterator

import httpx2

from gateway.domain import ChatChunk, ChatRequest, ChatResult
from gateway.providers.openai_compat import (
    chat_body,
    error_from_exception,
    error_from_response,
    parse_completion,
)
from gateway.settings import ProviderSettings


class MockProvider:
    """Calls ``POST {base_url}/chat/completions`` on the mock.

    Takes the app's shared client rather than making one: the client (and its connection
    pool) belongs to the app's lifespan, not to an adapter.
    """

    def __init__(
        self, client: httpx2.AsyncClient, settings: ProviderSettings, *, name: str = "mock"
    ) -> None:
        self._client = client
        self._name = name
        self._url = f"{str(settings.base_url).rstrip('/')}/chat/completions"
        self._headers = {}
        if settings.api_key is not None:
            self._headers["authorization"] = f"Bearer {settings.api_key.get_secret_value()}"
        # This provider's read timeout; connect and pool timeouts stay the client's.
        self._timeout = httpx2.Timeout(
            settings.timeout_s,
            connect=client.timeout.connect,
            pool=client.timeout.pool,
        )

    @property
    def name(self) -> str:
        return self._name

    async def complete(self, request: ChatRequest, *, model: str) -> ChatResult:
        try:
            response = await self._client.post(
                self._url,
                json=chat_body(request, model=model),
                headers=self._headers,
                timeout=self._timeout,
            )
        except httpx2.RequestError as exc:
            raise error_from_exception(exc, provider=self._name) from exc
        if not response.is_success:
            raise error_from_response(response, provider=self._name)
        return parse_completion(response.content, provider=self._name)

    def stream(self, request: ChatRequest, *, model: str) -> AsyncIterator[ChatChunk]:
        """Arrives with the SSE relay (T30). A plain ``def`` matches the protocol's
        signature exactly, so it can raise without pretending to be a generator."""
        raise NotImplementedError("MockProvider.stream() arrives in T30")
