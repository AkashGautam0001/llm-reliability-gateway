"""Provider adapters: each turns domain types into one provider's API calls and back."""

from gateway.providers.base import MissingAPIKeyError, Provider

__all__ = ["MissingAPIKeyError", "Provider"]
