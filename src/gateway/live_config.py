"""The config files in use, and replacing them while requests are running.

Everything built from the routing and pricing files is held in one immutable
``LiveConfig``. A reload builds a complete new one on the side, and only once it is valid
makes it current, by assigning one attribute. That assignment is atomic: a request reads
``current`` once, at its start, and works with that snapshot to its end, so it sees the
old config or the new one, never a mix. Requests in flight, streams included, are not
touched. A file with any problem is rejected before the assignment, so the config in use
stays.

What the gateway has learned survives a reload: breakers, retry budgets and bulkheads are
carried over, unless their own section of the config changed. An open breaker doesn't
send traffic back to a dead provider because someone edited an alias. When a section did
change, its part starts fresh; for bulkheads, calls in flight at that moment are not
counted by the new ones, so a provider can briefly have more than its limit.
"""

import asyncio
from collections.abc import Collection
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from gateway.core.clock import SYSTEM_CLOCK, Clock
from gateway.core.logging import get_logger
from gateway.cost import PriceTable, PricingConfigError, load_price_table, unpriced
from gateway.resilience.breaker import BreakerRegistry
from gateway.resilience.bulkhead import Bulkheads
from gateway.resilience.retry_budget import RetryBudgets
from gateway.routing import Router, RoutingConfig, RoutingConfigError, load_routing_config

log = get_logger("gateway.config")


@dataclass(frozen=True, slots=True)
class LiveConfig:
    """One consistent set of everything that comes from the config files."""

    router: Router
    prices: PriceTable
    breakers: BreakerRegistry
    retry_budgets: RetryBudgets
    bulkheads: Bulkheads


class ConfigManager:
    """Holds the current ``LiveConfig`` and replaces it on ``reload``."""

    def __init__(
        self,
        routing_path: Path,
        pricing_path: Path,
        *,
        known_providers: Collection[str],
        clock: Clock = SYSTEM_CLOCK,
    ) -> None:
        """Load both files. Raises ``RoutingConfigError`` or ``PricingConfigError``."""
        self._routing_path = routing_path
        self._pricing_path = pricing_path
        self._known_providers = known_providers
        self._clock = clock
        # One reload at a time: otherwise one that read the files earlier could finish
        # later, and put an older config back.
        self._lock = asyncio.Lock()
        routing, prices = self._read()
        self.current = LiveConfig(
            router=Router(routing),
            prices=prices,
            breakers=BreakerRegistry(routing.breaker, clock=clock),
            retry_budgets=RetryBudgets(routing.retry, clock=clock),
            bulkheads=Bulkheads(routing.bulkhead),
        )
        warn_unpriced(routing, prices)

    async def reload(self) -> tuple[LiveConfig, LiveConfig]:
        """Read both files again and switch to them. Returns the old and the new config.

        Raises ``RoutingConfigError`` or ``PricingConfigError``, with nothing changed, if
        either file is invalid, or was changed without a new ``version``.
        """
        async with self._lock:
            # In a thread: reading and parsing must not hold up the requests running.
            routing, prices = await asyncio.to_thread(self._read)
            old = self.current
            new = self._next(old, routing, prices)
            self.current = new  # the swap
        warn_unpriced(routing, prices)
        return old, new

    def _read(self) -> tuple[RoutingConfig, PriceTable]:
        routing = load_routing_config(self._routing_path, known_providers=self._known_providers)
        return routing, load_price_table(self._pricing_path)

    def _next(self, old: LiveConfig, routing: RoutingConfig, prices: PriceTable) -> LiveConfig:
        before = old.router.config
        # Two different configs with one version would make the version in the logs
        # meaningless. This also catches a file read while it was still being written.
        # A lower version is fine: that is how to go back to an earlier config.
        if routing != before and routing.version == before.version:
            raise RoutingConfigError(_not_bumped("routing config", self._routing_path, before))
        if prices != old.prices and prices.version == old.prices.version:
            raise PricingConfigError(_not_bumped("price table", self._pricing_path, old.prices))
        return LiveConfig(
            # An unchanged config keeps its router, and so the time its aliases took effect.
            router=old.router if routing == before else Router(routing),
            prices=prices,
            breakers=(
                old.breakers
                if routing.breaker == before.breaker
                else BreakerRegistry(routing.breaker, clock=self._clock)
            ),
            retry_budgets=(
                old.retry_budgets
                if routing.retry == before.retry
                else RetryBudgets(routing.retry, clock=self._clock)
            ),
            bulkheads=(
                old.bulkheads
                if routing.bulkhead == before.bulkhead
                else Bulkheads(routing.bulkhead)
            ),
        )


def _not_bumped(what: str, path: Path, current: RoutingConfig | PriceTable) -> str:
    return (
        f"{path}: the {what} changed but its version is still {current.version}; "
        "bump version on every change"
    )


def unpriced_models(routing: RoutingConfig, prices: PriceTable) -> list[tuple[str, str]]:
    """The routed (provider, model) pairs with no price in force now."""
    routed = [(provider, model) for provider, models in routing.models.items() for model in models]
    return unpriced(prices, routed, datetime.now(UTC))


def warn_unpriced(routing: RoutingConfig, prices: PriceTable) -> None:
    """Log each routed model without a price. Not an error: it is served, but its
    requests can't be costed."""
    for provider, model in unpriced_models(routing, prices):
        log.warning("price_missing", provider=provider, model=model)
