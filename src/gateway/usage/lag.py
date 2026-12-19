"""How far behind the usage pipeline is: the age of the oldest event in the stream that
no worker has written and acknowledged yet.

Age, not count: a backlog of 500 is nothing on a busy gateway and an outage on a quiet
one, while "usage is 10 minutes behind" means the same on both. A worker that has
stopped shows up as a lag that grows by a second every second.
"""

from typing import Any

from redis.asyncio import Redis
from redis.exceptions import ResponseError


async def pipeline_lag_s(client: Redis, *, stream: str, group: str) -> float:
    """Seconds since the oldest unwritten event was published; 0 with none waiting.

    Raises ``RedisError`` when Redis can't be reached.
    """
    try:
        groups: list[dict[str, Any]] = await client.xinfo_groups(stream)
    except ResponseError as exc:
        if "no such key" not in str(exc):
            raise
        return 0.0  # no stream: nothing was ever published
    ours = next((g for g in groups if _text(g["name"]) == group), None)
    oldest: str | None
    if ours is not None and ours["pending"]:
        # Delivered to a worker, not acknowledged. Always older than anything undelivered.
        summary = await client.xpending(stream, group)
        oldest = None if summary["min"] is None else _text(summary["min"])
    else:
        # The first entry after the last one delivered; without a group (no worker has
        # ever run), the first one there is.
        start = "-" if ours is None else f"({_text(ours['last-delivered-id'])}"
        entries: Any = await client.xrange(stream, min=start, count=1)
        oldest = _text(entries[0][0]) if entries else None
    if oldest is None:
        return 0.0
    # An entry's id starts with its time in ms on Redis's clock, so compare with that one.
    seconds, micros = await client.time()
    published_ms = int(oldest.split("-")[0])
    return max(0.0, seconds + micros / 1_000_000 - published_ms / 1000)


def _text(value: bytes | str) -> str:
    return value.decode() if isinstance(value, bytes) else value
