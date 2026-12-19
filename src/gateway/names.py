"""Looking up one server's name without getting in the way of every other lookup."""

import asyncio
import socket
from concurrent.futures import ThreadPoolExecutor


class NameCheck:
    """Checks that a name resolves, on a thread of its own.

    The event loop's lookups share a few threads: uvloop runs two at a time for the whole
    process. A name that no longer exists (a stopped container's) can take seconds to fail,
    and a caller's timeout doesn't free the thread. So a dependency that has gone, looked up
    for every request, would keep healthy providers from being looked up too, and take them
    down with it.

    Check the name here first, and use the loop's lookup only once it has succeeded. All
    callers waiting at once share a single lookup.
    """

    def __init__(self) -> None:
        self._thread = ThreadPoolExecutor(max_workers=1, thread_name_prefix="name-check")
        self._lookups: dict[tuple[str, int], asyncio.Future[object]] = {}

    async def __call__(self, host: str, port: int) -> None:
        """Raise ``OSError`` if ``host`` doesn't resolve. Cancelling (or timing out) stops
        the wait, not the lookup, which the next caller then joins."""
        key = (host, port)
        lookup = self._lookups.get(key)
        if lookup is None:
            loop = asyncio.get_running_loop()
            lookup = loop.run_in_executor(self._thread, socket.getaddrinfo, host, port)
            self._lookups[key] = lookup
            lookup.add_done_callback(lambda done: self._finished(key, done))
        await asyncio.shield(lookup)

    def _finished(self, key: tuple[str, int], lookup: asyncio.Future[object]) -> None:
        del self._lookups[key]
        if not lookup.cancelled():
            lookup.exception()  # seen, even if every caller has given up waiting
