"""From a model alias to the ordered list of candidates that may serve it.

The order is decided by the alias's strategy. Each strategy is a function from the
configured candidates (and a random source) to an ordering: the Strategy pattern, in the
form Python favours, a table of functions rather than a class hierarchy.
"""

import random
import time
from collections.abc import Callable, Mapping, Sequence
from types import MappingProxyType

from gateway.core.errors import ModelNotFoundError, NoCapableCandidateError
from gateway.domain import ChatRequest
from gateway.routing.capabilities import Capability, estimate_tokens, required_capabilities
from gateway.routing.config import AliasConfig, Candidate, RoutingConfig, Strategy

Ordering = Callable[[Sequence[Candidate], random.Random], list[Candidate]]


def failover(candidates: Sequence[Candidate], rng: random.Random) -> list[Candidate]:
    """Always the listed order: the first is the primary, the rest are fallbacks."""
    return list(candidates)


def weighted_failover(candidates: Sequence[Candidate], rng: random.Random) -> list[Candidate]:
    """Pick the first candidate at random, in proportion to its weight; the others follow
    in listed order as fallbacks. A weight of 0 never goes first but can still serve as a
    fallback. If every weight is 0 (possible once capability filtering has removed the
    weighted candidates), the listed order is used."""
    if not any(c.weight for c in candidates):
        return list(candidates)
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

    def has_alias(self, name: str) -> bool:
        return name in self.config.aliases

    def alias(self, name: str) -> AliasConfig:
        """The config of the alias ``name``; ``ModelNotFoundError`` (404) if there is none."""
        alias_config = self.config.aliases.get(name)
        if alias_config is None:
            raise ModelNotFoundError(f"The model {name!r} does not exist.")
        return alias_config

    def candidates(
        self, alias: str, request: ChatRequest, *, streaming: bool = False
    ) -> list[Candidate]:
        """The candidates that can serve ``request``, best first. Never empty.

        Candidates lacking a capability the request needs (tools, JSON mode, vision,
        streaming), or whose context window is too small for it, are dropped *before*
        the strategy orders the rest: a weighted pick only chooses among capable ones.
        Raises ``ModelNotFoundError`` or ``NoCapableCandidateError``.
        """
        alias_config = self.alias(alias)
        required = required_capabilities(request, streaming=streaming)
        tokens = estimate_tokens(request)
        missing = Capability(0)
        too_small = False
        capable = []
        for candidate in alias_config.candidates:
            spec = self.config.spec(candidate)
            lacks = required & ~spec.capabilities
            fits = tokens <= spec.context_window
            if not lacks and fits:
                capable.append(candidate)
            missing |= lacks
            too_small = too_small or not fits
        if not capable:
            needs = [*missing.names()]
            if too_small:
                needs.append(f"a context window of at least ~{tokens:,} tokens")
            msg = f"No model behind {alias!r} can serve this request. It needs: {', '.join(needs)}."
            raise NoCapableCandidateError(msg)
        return STRATEGIES[alias_config.strategy](capable, self._rng)
