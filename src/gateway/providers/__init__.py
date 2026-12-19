"""Provider adapters: each turns domain types into one provider's API calls and back."""

from typing import Final

from gateway.providers.base import CallTimeouts, MissingAPIKeyError, Provider

# Every provider the gateway has an adapter for. A running gateway knows the ones whose
# API key is set; checking a config file without those keys (in CI) uses this.
PROVIDER_NAMES: Final = frozenset({"mock", "openai", "anthropic"})

__all__ = ["PROVIDER_NAMES", "CallTimeouts", "MissingAPIKeyError", "Provider"]
