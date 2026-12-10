"""Adapter for the OpenAI API.

Our wire format *is* OpenAI's, so the request and response mapping is shared with the
mock (``openai_compat``). What is specific to OpenAI lives in configuration (a required
key, the optional organization and project headers) and in the error mapping, which knows
OpenAI's codes: ``insufficient_quota``, ``content_policy_violation``, ``retry-after-ms``.
"""

import httpx2

from gateway.providers.base import MissingAPIKeyError
from gateway.providers.openai_compat import OpenAICompatibleProvider
from gateway.settings import OpenAISettings


class OpenAIProvider(OpenAICompatibleProvider):
    def __init__(
        self, client: httpx2.AsyncClient, settings: OpenAISettings, *, name: str = "openai"
    ) -> None:
        if settings.api_key is None or not settings.api_key.get_secret_value():
            msg = "the OpenAI adapter needs an API key (GATEWAY_OPENAI__API_KEY)"
            raise MissingAPIKeyError(msg)
        headers = {}
        if settings.organization:
            headers["openai-organization"] = settings.organization
        if settings.project:
            headers["openai-project"] = settings.project
        super().__init__(
            client,
            name=name,
            base_url=str(settings.base_url),
            timeout_s=settings.timeout_s,
            api_key=settings.api_key,
            headers=headers,
        )
