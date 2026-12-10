"""Adapter for our own mock provider (``mock_provider/``), which speaks OpenAI's format.

The first ``Provider`` implementation, against an upstream we can make fail on demand.
"""

import httpx2

from gateway.providers.openai_compat import OpenAICompatibleProvider
from gateway.settings import ProviderSettings


class MockProvider(OpenAICompatibleProvider):
    """Calls ``POST {base_url}/chat/completions`` on the mock. A key is optional."""

    def __init__(
        self, client: httpx2.AsyncClient, settings: ProviderSettings, *, name: str = "mock"
    ) -> None:
        super().__init__(
            client,
            name=name,
            base_url=str(settings.base_url),
            timeout_s=settings.timeout_s,
            api_key=settings.api_key,
        )
