"""Routing: from a model alias to the provider candidates that may serve it."""

from gateway.routing.capabilities import Capability, estimate_tokens, required_capabilities
from gateway.routing.config import (
    AliasConfig,
    BreakerConfig,
    CacheConfig,
    Candidate,
    ModelSpec,
    RetryConfig,
    RoutingConfig,
    RoutingConfigError,
    Strategy,
    Timeouts,
    load_routing_config,
    parse_routing_config,
)
from gateway.routing.router import STRATEGIES, Router

__all__ = [
    "STRATEGIES",
    "AliasConfig",
    "BreakerConfig",
    "CacheConfig",
    "Candidate",
    "Capability",
    "ModelSpec",
    "RetryConfig",
    "Router",
    "RoutingConfig",
    "RoutingConfigError",
    "Strategy",
    "Timeouts",
    "estimate_tokens",
    "load_routing_config",
    "parse_routing_config",
    "required_capabilities",
]
