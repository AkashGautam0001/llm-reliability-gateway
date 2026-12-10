"""Routing: from a model alias to the provider candidates that may serve it."""

from gateway.routing.config import (
    AliasConfig,
    BreakerConfig,
    CacheConfig,
    Candidate,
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
    "RetryConfig",
    "Router",
    "RoutingConfig",
    "RoutingConfigError",
    "Strategy",
    "Timeouts",
    "load_routing_config",
    "parse_routing_config",
]
