"""From a model alias to the ordered list of candidates that may serve it.

The order is decided by the alias's strategy. Each strategy is a function from the
configured candidates (and a random source) to an ordering: the Strategy pattern, in the
form Python favours, a table of functions rather than a class hierarchy.
"""

import random
import time
from collections.abc import Callable, Mapping, Sequence
from types import MappingProxyType

from gateway.core.errors import ModelNotFoundError
from gateway.domain import ChatRequest
from gateway.routing.config import AliasConfig, Candidate, RoutingConfig, Strategy

Ordering = Callable[[Sequence[Candidate], random.Random], list[Candidate]]


def failover(candidates: Sequence[Candidate], rng: random.Random) -> list[Candidate]:
    """Always the listed order: the first is the primary, the rest are fallbacks."""
    return list(candidates)


def weighted_failover(candidates: Sequence[Candidate], rng: random.Random) -> list[Candidate]:
    """Pick the first candidate at random, in proportion to its weight; the others follow
    in listed order as fallbacks. A weight of 0 never goes first but can still serve as a
    fallback. (The config guarantees at least one weight is above 0.)"""
    first = rng.choices(candidates, weights=[c.weight for c in candidates])[0]
    return [first, *(c for c in candidates if c is not first)]


STRATEGIES: Mapping[Strategy, Ordering] = MappingProxyType(
    {
        Strategy.FAILOVER: failover,
        Strategy.WEIGHTED_FAILOVER: weighted_failover,
    }
)


class Router:
    """Resolves aliases using one validated, immutable ``RoutingConfig``."""

    def __init__(self, config: RoutingConfig, *, rng: random.Random | None = None) -> None:
        self.config = config
        # Injected so tests can seed it. Not for security: which candidate serves a
        # request is not a secret, so the fast non-cryptographic generator is right here.
        self._rng = rng or random.Random()  # noqa: S311
        # When this config took effect: the `created` time /v1/models reports for aliases.
        self.loaded_at = int(time.time())

    @property
    def aliases(self) -> list[str]:
        return sorted(self.config.aliases)

    def alias(self, name: str) -> AliasConfig:
        """The config of the alias ``name``; ``ModelNotFoundError`` (404) if there is none."""
        alias_config = self.config.aliases.get(name)
        if alias_config is None:
            raise ModelNotFoundError(f"The model {name!r} does not exist.")
        return alias_config

    def candidates(self, alias: str, request: ChatRequest) -> list[Candidate]:
        """The candidates to try for ``alias``, best first. Never empty.

        ``request`` is not used yet: capability filtering (tools, vision, JSON mode,
        context length) will drop candidates that can't serve it.
        """
        alias_config = self.alias(alias)
        return STRATEGIES[alias_config.strategy](alias_config.candidates, self._rng)
