"""A small in-process cache whose entries expire, with a hard cap on its size."""

from collections import OrderedDict

from gateway.core.clock import SYSTEM_CLOCK, Clock


class TTLCache[K, V]:
    """Entries live ``ttl_s`` seconds; past ``max_size``, the least recently used goes.

    Both bounds matter. The TTL caps how stale an answer can be (a revoked key keeps
    working at most that long). The size cap keeps memory fixed no matter how many
    distinct keys callers present: an unbounded cache is a memory leak that an attacker
    can drive.

    Not thread-safe; it needs no lock in asyncio, where nothing runs between awaits and
    no method here awaits.
    """

    def __init__(self, *, ttl_s: float, max_size: int, clock: Clock = SYSTEM_CLOCK) -> None:
        if ttl_s <= 0 or max_size < 1:
            msg = "ttl_s must be positive and max_size at least 1"
            raise ValueError(msg)
        self._ttl_s = ttl_s
        self._max_size = max_size
        self._clock = clock
        self._entries: OrderedDict[K, tuple[float, V]] = OrderedDict()

    def get(self, key: K) -> V | None:
        entry = self._entries.get(key)
        if entry is None:
            return None
        expires_at, value = entry
        if self._clock.monotonic() >= expires_at:
            del self._entries[key]
            return None
        self._entries.move_to_end(key)  # most recently used goes last
        return value

    def __contains__(self, key: K) -> bool:
        return self.get(key) is not None

    def put(self, key: K, value: V) -> None:
        self._entries[key] = (self._clock.monotonic() + self._ttl_s, value)
        self._entries.move_to_end(key)
        while len(self._entries) > self._max_size:
            self._entries.popitem(last=False)  # the least recently used

    def pop(self, key: K) -> None:
        self._entries.pop(key, None)

    def __len__(self) -> int:
        """Entries held, including expired ones not yet looked at (they still use memory)."""
        return len(self._entries)
