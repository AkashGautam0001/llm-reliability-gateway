"""Admission control: a cap on requests in flight in the whole gateway.

Under overload, a server that admits everything gets slower for *everyone*. By Little's
Law (in flight = arrival rate x latency), when requests arrive faster than they finish,
the number in flight grows, so does each one's wait, and soon every request is slow,
most past their client's timeout: work done for nobody. Rejecting the excess at once
keeps the admitted requests fast, and a fast 503 tells the client to back off or try
another replica, which a slow 504 never does.

``AdmissionLimiter`` admits up to ``max_in_flight`` requests. Past that, up to
``max_queue`` more may wait, each at most ``max_wait_s``, for one to finish: a small
queue absorbs a burst that is over in milliseconds. Everything else is refused at once.
The queue is *bounded*, in length and in time: an unbounded queue is exactly the slow
collapse this exists to prevent.
"""

import asyncio


class AdmissionLimiter:
    """``try_acquire`` and ``release`` must pair up. One event loop, no locking needed."""

    def __init__(self, max_in_flight: int, *, max_queue: int, max_wait_s: float) -> None:
        if max_in_flight < 1 or max_queue < 0 or max_wait_s < 0:
            msg = (
                f"invalid admission limits: max_in_flight={max_in_flight}, "
                f"max_queue={max_queue}, max_wait_s={max_wait_s}"
            )
            raise ValueError(msg)
        self.max_in_flight = max_in_flight
        self._max_queue = max_queue
        self._max_wait_s = max_wait_s
        self._semaphore = asyncio.Semaphore(max_in_flight)
        self._in_flight = 0
        self._queued = 0
        self._idle = asyncio.Event()
        self._idle.set()

    @property
    def in_flight(self) -> int:
        return self._in_flight

    @property
    def queued(self) -> int:
        return self._queued

    async def try_acquire(self) -> bool:
        """Admit a request: now, after a short wait in the queue, or not at all."""
        if not self._semaphore.locked():
            await self._semaphore.acquire()  # a free slot: returns without waiting
        elif self._queued >= self._max_queue or self._max_wait_s <= 0:
            return False  # the queue is full (or there is none): refuse at once
        else:
            self._queued += 1
            try:
                async with asyncio.timeout(self._max_wait_s):
                    await self._semaphore.acquire()
            except TimeoutError:
                return False
            finally:
                self._queued -= 1
        self._in_flight += 1
        self._idle.clear()
        return True

    async def wait_idle(self, timeout_s: float) -> bool:
        """Wait until no request is in flight; False if that takes over ``timeout_s``."""
        try:
            async with asyncio.timeout(timeout_s):
                await self._idle.wait()
        except TimeoutError:
            return False
        return True

    def release(self) -> None:
        if self._in_flight == 0:
            msg = "admission released more often than acquired"
            raise RuntimeError(msg)
        self._in_flight -= 1
        if self._in_flight == 0:
            self._idle.set()
        self._semaphore.release()
