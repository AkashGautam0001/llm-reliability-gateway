"""Coalescing: identical requests in flight at once share one upstream call.

Without it, a popular prompt that isn't cached yet is a stampede: 50 identical requests
arriving together are 50 misses and 50 upstream calls, all paying for the same answer.
With it, the first (the leader) makes the call and the other 49 (followers) wait for its
result: one call, one charge.

The call runs in a task of its own, not in the leader's request. If the leader's client
goes away, its request is cancelled, but the call goes on for the followers (and the
cache), bounded by the leader's deadline like any call. A follower that leaves only stops
waiting: ``asyncio.shield`` keeps its cancellation from reaching the shared task.

An upstream error reaches every waiter: they asked the same question at the same moment,
and a retry storm of 50 is what coalescing exists to prevent.

Per instance, in memory: a dict of tasks. Coalescing across instances would need the
leader to publish its result through Redis (a lock key, then pub/sub or polling for the
answer), which costs a round trip on every miss and a failure mode of its own. With N
instances a stampede costs at most N calls, which is good enough.
"""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Flight[T]:
    """One caller's place in a shared call."""

    task: asyncio.Task[T]
    leader: bool  # True for the caller that started the call

    async def wait(self) -> T:
        """The call's result, or its exception raised again."""
        return await asyncio.shield(self.task)


class Singleflight[T]:
    """Shares one in-flight call per key among the callers that ask for it."""

    def __init__(self) -> None:
        self._calls: dict[str, asyncio.Task[T]] = {}

    def __len__(self) -> int:
        """Calls in flight."""
        return len(self._calls)

    def join(self, key: str, call: Callable[[], Awaitable[T]]) -> Flight[T]:
        """Join the call in flight for ``key``, or start ``call`` as it.

        Synchronous, so nothing runs between the lookup and the insert: two callers can
        never both become the leader.
        """
        running = self._calls.get(key)
        if running is not None:
            return Flight(running, leader=False)
        task = asyncio.create_task(self._run(key, call), name=f"singleflight:{key}")
        task.add_done_callback(_retrieve)
        self._calls[key] = task
        return Flight(task, leader=True)

    async def aclose(self) -> None:
        """On shutdown, once no request is left: cancel the calls still running (their
        callers have gone) and wait until each has let go of its connection."""
        tasks = list(self._calls.values())
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.wait(tasks)

    async def _run(self, key: str, call: Callable[[], Awaitable[T]]) -> T:
        try:
            return await call()
        finally:
            # As the call ends, before any waiter resumes: a request arriving after it
            # finds no call to join and goes to the cache, which now has the answer.
            del self._calls[key]


def _retrieve(task: asyncio.Task[object]) -> None:
    """Mark the task's exception as seen. Everyone waiting has it already; with nobody
    left waiting, asyncio would otherwise log "Task exception was never retrieved"."""
    if not task.cancelled():
        task.exception()
