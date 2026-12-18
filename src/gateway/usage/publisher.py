"""Publishing usage events to a Redis stream, off the request's path.

``publish`` returns at once: the ``XADD`` runs in a task of its own, after the response
has been sent. That is fire-and-forget, made safe three ways:

* every task is held in a set until it ends. The event loop keeps only a weak reference
  to a task, so one nobody holds can be garbage-collected halfway through;
* a task never ends with an exception: a failure is caught, logged and counted. An
  exception nobody retrieves only shows up as a warning at garbage collection, and a
  usage event must never fail the request it describes;
* at most ``max_pending`` tasks exist at once. With Redis slow or down, each send waits
  for its timeout, and without a cap they would pile up in memory. Past it, events are
  dropped and counted.

On shutdown, ``aclose`` gives the sends in progress a moment to finish.
"""

import asyncio
from dataclasses import dataclass
from typing import Protocol

from redis.asyncio import Redis

from gateway.core.logging import get_logger
from gateway.usage.events import UsageEvent

log = get_logger("gateway.usage")


class UsageSink(Protocol):
    """Where the request-context middleware hands each finished request's event."""

    def publish(self, event: UsageEvent) -> None:
        """Send ``event`` in the background. Returns at once and never raises."""
        ...


@dataclass(slots=True)
class PublisherStats:
    """Counts since startup, for tests now and metrics later."""

    published: int = 0
    failed: int = 0  # the XADD raised: Redis down, slow, or refusing
    dropped: int = 0  # never sent: too many sends already waiting


class RedisUsagePublisher:
    """``XADD``s each event to ``stream``, trimmed to about ``max_len`` entries."""

    def __init__(self, client: Redis, *, stream: str, max_len: int, max_pending: int) -> None:
        self._client = client
        self._stream = stream
        self._max_len = max_len
        self._max_pending = max_pending
        self._tasks: set[asyncio.Task[None]] = set()
        self.stats = PublisherStats()

    @property
    def pending(self) -> int:
        return len(self._tasks)

    def publish(self, event: UsageEvent) -> None:
        if len(self._tasks) >= self._max_pending:
            self.stats.dropped += 1
            log.warning("usage_event_dropped", usage_event_id=str(event.id), reason="backlog")
            return
        task = asyncio.create_task(self._send(event), name="usage-publish")
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _send(self, event: UsageEvent) -> None:
        try:
            # MAXLEN ~: Redis trims whole internal nodes only, which is far cheaper than
            # an exact cap; the stream may run a little past max_len.
            await self._client.xadd(
                self._stream,
                event.to_fields(),  # type: ignore[arg-type]
                maxlen=self._max_len,
                approximate=True,
            )
        except asyncio.CancelledError:
            self.stats.failed += 1
            log.warning("usage_publish_failed", usage_event_id=str(event.id), error="cancelled")
            raise
        except Exception as exc:  # whatever it is, it must not escape the task
            self.stats.failed += 1
            log.warning(
                "usage_publish_failed", usage_event_id=str(event.id), error=type(exc).__name__
            )
        else:
            self.stats.published += 1

    async def drain(self) -> None:
        """Until every send started so far has ended. For tests, and ``aclose``."""
        while self._tasks:
            await asyncio.wait(list(self._tasks))

    async def aclose(self, timeout_s: float) -> None:
        """Wait up to ``timeout_s`` for sends in progress, then cancel what's left (each
        is logged as failed). Call before the Redis client is closed."""
        try:
            await asyncio.wait_for(self.drain(), timeout_s)
        except TimeoutError:
            for task in list(self._tasks):
                task.cancel()
            if self._tasks:
                await asyncio.wait(list(self._tasks))
