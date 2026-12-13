"""Bulkheads: a cap on how many calls each provider may have in flight at once.

Every adapter shares one HTTP client, so one connection pool. A provider that turns slow
keeps its connections busy for longer and longer; without a cap its calls end up holding
the whole pool, and calls to a perfectly healthy provider queue behind them. One slow
dependency becomes everyone's outage.

A bulkhead (named after a ship's watertight compartments) gives each provider its own
``asyncio.Semaphore``. A call takes a slot before it goes out and gives it back when it
ends (for a stream, when the stream ends). When every slot is taken, the call waits at
most ``max_wait_s`` for one, and then the executor moves on to the next candidate
instead: a full bulkhead means "this provider is busy", and waiting longer only adds
latency the client pays for.

Sizes are per provider (``bulkhead.providers``), defaulting to ``max_concurrent``. Keep
each one below the HTTP pool's ``max_connections``, or a single provider can still fill
the pool.
"""

import asyncio

from gateway.routing.config import BulkheadConfig


class Bulkhead:
    """One provider's slots. ``try_acquire`` and ``release`` must pair up."""

    def __init__(self, limit: int, *, max_wait_s: float) -> None:
        if limit < 1 or max_wait_s < 0:
            msg = f"invalid bulkhead: limit={limit}, max_wait_s={max_wait_s}"
            raise ValueError(msg)
        self.limit = limit
        self._max_wait_s = max_wait_s
        self._semaphore = asyncio.Semaphore(limit)
        self._in_use = 0

    @property
    def in_use(self) -> int:
        return self._in_use

    async def try_acquire(self, *, max_wait_s: float | None = None) -> bool:
        """Take a slot, waiting at most ``max_wait_s`` (default: the configured wait).

        False when none came free in time. A caller passes a shorter wait when its
        deadline is closer than the configured one.
        """
        wait_s = self._max_wait_s if max_wait_s is None else min(max_wait_s, self._max_wait_s)
        if self._semaphore.locked() and wait_s <= 0:
            return False  # full, and no time to wait: don't even queue
        try:
            async with asyncio.timeout(wait_s):
                await self._semaphore.acquire()
        except TimeoutError:
            return False
        self._in_use += 1
        return True

    def release(self) -> None:
        if self._in_use == 0:
            msg = "bulkhead released more often than acquired"
            raise RuntimeError(msg)
        self._in_use -= 1
        self._semaphore.release()


class Bulkheads:
    """One bulkhead per provider, made on first use, shared by every request."""

    def __init__(self, config: BulkheadConfig) -> None:
        self._config = config
        self._bulkheads: dict[str, Bulkhead] = {}

    def get(self, provider: str) -> Bulkhead:
        bulkhead = self._bulkheads.get(provider)
        if bulkhead is None:
            limit = self._config.providers.get(provider, self._config.max_concurrent)
            bulkhead = Bulkhead(limit, max_wait_s=self._config.max_wait_s)
            self._bulkheads[provider] = bulkhead
        return bulkhead

    def in_use(self) -> dict[str, int]:
        """Slots taken per provider, for every bulkhead made so far."""
        return {provider: bulkhead.in_use for provider, bulkhead in self._bulkheads.items()}
