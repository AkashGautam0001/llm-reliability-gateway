"""The reaper: releases budget reservations whose request never settled them.

A request settles its reservation in a ``finally``, which covers every way it can end
except one: its gateway process dying (a crash, an OOM kill, a pod evicted mid-call).
Its reservation would then hold budget until the period's counters expire, a day or a
month later. So every reservation is indexed by when it counts as abandoned (its
request's deadline plus a margin: no live request can still settle it after that), and
the reaper releases what is past that time (``lua/budget_reap.lua``) and logs each one.

Every instance runs a reaper, so there is one wherever the gateway runs, but only one
reaps at a time: each round starts by taking a lock in Redis, ``SET key token NX PX
ttl``, which only one caller can win while the key exists. ``NX``: set only if absent.
``PX``: it expires by itself, so an instance that dies holding it blocks the others
for ``lock_ttl_s`` at most. Releasing checks the token first (in Lua, atomically), so
an instance whose lock expired mid-round can't delete the lock another one now holds.

Reaping twice would be harmless anyway (a record is deleted as it is released, so it
is released once); the lock saves the duplicate work and duplicate log lines.
"""

import asyncio
import contextlib
import uuid
from dataclasses import dataclass
from decimal import Decimal
from typing import Final

from redis.asyncio import Redis
from redis.exceptions import RedisError

from gateway.core.logging import get_logger
from gateway.cost import format_usd
from gateway.limits.budget import RESERVATION_INDEX, from_nanos
from gateway.redis import LuaScript

BUDGET_REAP: Final = LuaScript.from_package("gateway.limits", "budget_reap")
# Delete the lock only if it still holds our token: it may have expired and been taken.
RELEASE_LOCK: Final = LuaScript(
    "release_lock",
    "if redis.call('GET', KEYS[1]) == ARGV[1] then return redis.call('DEL', KEYS[1]) end\n"
    "return 0\n",
)
LOCK_KEY: Final = "bud:reaper:lock"
# Rounds per lock: a backlog bigger than this waits for the next interval, so one round
# can't hold the lock (and Redis) for long.
MAX_BATCHES: Final = 10

log = get_logger("gateway.limits")


@dataclass(frozen=True, slots=True)
class Reaped:
    """One reservation released by the reaper."""

    record: str
    request_id: str
    estimate: Decimal


class BudgetReaper:
    def __init__(
        self,
        client: Redis,
        *,
        interval_s: float,
        batch: int,
        lock_ttl_s: float = 30.0,
    ) -> None:
        self._client = client
        self.interval_s = interval_s
        self.batch = batch
        self.lock_ttl_s = lock_ttl_s
        self._stopping = asyncio.Event()

    async def reap_once(self) -> list[Reaped] | None:
        """Release every abandoned reservation (up to ``MAX_BATCHES`` batches), if this
        instance wins the lock. Returns what was released, or None if another instance
        holds the lock. Raises ``RedisError`` if Redis can't be reached."""
        token = uuid.uuid4().hex
        acquired = await self._client.set(
            LOCK_KEY, token, nx=True, px=max(1, int(self.lock_ttl_s * 1000))
        )
        if not acquired:
            return None
        try:
            reaped: list[Reaped] = []
            for _ in range(MAX_BATCHES):
                batch = await self._reap_batch()
                reaped += batch
                if len(batch) < self.batch:
                    break
            return reaped
        finally:
            await RELEASE_LOCK(self._client, keys=[LOCK_KEY], args=[token])

    async def _reap_batch(self) -> list[Reaped]:
        reply = await BUDGET_REAP(self._client, keys=[RESERVATION_INDEX], args=[self.batch])
        if not isinstance(reply, list) or len(reply) % 3:  # pragma: no cover
            msg = f"unexpected reply from {BUDGET_REAP!r}: {reply!r}"
            raise RuntimeError(msg)
        reaped = [
            Reaped(_text(record), _text(request_id), from_nanos(int(estimate)))
            for record, request_id, estimate in zip(
                reply[0::3], reply[1::3], reply[2::3], strict=True
            )
        ]
        for item in reaped:
            # A warning: each one is a request that died without settling.
            log.warning(
                "budget_reservation_reaped",
                reservation=item.record,
                request_id=item.request_id,
                estimate_usd=format_usd(item.estimate),
            )
        return reaped

    async def run(self) -> None:
        """Reap every ``interval_s`` until ``stop``. A failed round (Redis down) is
        logged and the next one tried: the reaper must outlive any outage.

        The first round is an interval after startup, not at once: an instance that
        starts and stops quickly never touches Redis, and nothing is lost by waiting,
        since a reservation is only reaped a margin after its deadline anyway.
        """
        while not await self._wait_interval():
            try:
                await self.reap_once()
            except RedisError as exc:
                log.warning("budget_reap_failed", error_type=type(exc).__name__)
            # Anything else is a bug, but still no reason to stop reaping for good.
            except Exception:
                log.exception("budget_reap_failed")

    async def _wait_interval(self) -> bool:
        """Sleep ``interval_s``, waking at once on ``stop``. True if stopping."""
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self._stopping.wait(), self.interval_s)
        return self._stopping.is_set()

    def stop(self) -> None:
        """Make ``run`` return after the round in progress, if any.

        Gentler than cancelling: a round cancelled in the middle of a Redis command
        leaves that connection half-used, to be discarded rather than returned to the
        pool. A round is short (each call is bounded by the client's socket timeout).
        """
        self._stopping.set()


def _text(value: object) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)
