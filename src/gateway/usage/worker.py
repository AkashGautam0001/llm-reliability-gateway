"""The usage worker: moves usage events from the Redis stream into ``usage_events``, and
keeps their daily rollup up to date (see ``gateway.usage.rollup``).

It runs as its own process (``gateway worker usage``), never inside the gateway: a slow
or down PostgreSQL then delays usage rows, not requests.

Delivery is at least once, and the write is idempotent, so each event ends up as
exactly one row ("effectively once"):

* workers read through a consumer group (``XREADGROUP``). Redis remembers every entry
  it delivered until the worker acknowledges it (``XACK``): its *pending* list;
* a batch is acknowledged only after its rows are committed. A worker that dies in
  between leaves the batch pending, and it is delivered again: to the same worker when
  it restarts (it reads its own pending entries first), or to another one once the
  entries have sat unacknowledged for ``claim_idle_s`` (``XAUTOCLAIM``);
* a batch written twice is harmless: ``INSERT ... ON CONFLICT (id) DO NOTHING`` skips
  every row already there, ``id`` being the event's own, made once by the gateway.

An entry that can never be written (not a usage event, or a row the table's
constraints refuse) is copied to a dead-letter stream with the reason and then
acknowledged, so it can't hold up the entries behind it forever.
"""

import asyncio
import contextlib
import signal
import socket
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any, Final

from redis.asyncio import Redis
from redis.exceptions import RedisError, ResponseError
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.exc import DataError, IntegrityError, SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from gateway.core.logging import get_logger
from gateway.db import UsageEvent as UsageEventRow
from gateway.db import create_db_engine, create_session_factory
from gateway.redis import create_redis_client
from gateway.settings import Settings, UsageWorkerSettings
from gateway.usage.events import UsageEvent
from gateway.usage.rollup import UsageRollup

log = get_logger("gateway.usage.worker")

# What the database refuses for a row's content: retrying it would fail the same way.
_REFUSED: Final = (IntegrityError, DataError)


@dataclass(frozen=True, slots=True)
class Entry:
    """A stream entry as delivered. ``fields`` is None for one trimmed from the stream
    after it was delivered: nothing is left to write."""

    id: str
    fields: dict[bytes, bytes] | None


@dataclass(slots=True)
class WriterStats:
    """Counts since startup."""

    batches: int = 0
    inserted: int = 0  # new rows
    duplicates: int = 0  # events already written: a batch delivered again
    dead_lettered: int = 0


@dataclass(frozen=True, slots=True)
class _Rejected:
    entry: Entry
    reason: str


class UsageWriter:
    def __init__(
        self,
        redis: Redis,
        sessions: async_sessionmaker[AsyncSession],
        *,
        stream: str,
        consumer: str,
        settings: UsageWorkerSettings,
    ) -> None:
        self._redis = redis
        self._sessions = sessions
        self.stream = stream
        self.consumer = consumer
        self.group = settings.group
        self._settings = settings
        self.stats = WriterStats()
        self._stopping = asyncio.Event()
        # Start with this consumer's own pending entries: a batch it read before it last
        # stopped (or crashed), and never acknowledged.
        self._recovering = True

    async def ensure_group(self) -> None:
        """Create the consumer group, and the stream, if they don't exist yet. A new
        group starts at the stream's beginning: events published before any worker
        ever ran are written too."""
        try:
            await self._redis.xgroup_create(self.stream, self.group, id="0", mkstream=True)
        except ResponseError as exc:
            if "BUSYGROUP" not in str(exc):  # BUSYGROUP: it exists already
                raise

    async def process_once(self, *, block: bool = True) -> int:
        """Write one batch and acknowledge it. Returns how many entries it held (0: the
        stream had nothing for us, after waiting ``block_s`` if ``block``)."""
        entries = await self._next_batch(block=block)
        if entries:
            await self._handle(entries)
        return len(entries)

    async def run(self) -> None:
        """Write batches until ``stop``. A failed round (Redis or PostgreSQL down) is
        logged and retried after ``retry_s``: its entries stay pending, unacknowledged,
        and this worker reads them again first."""
        while not self._stopping.is_set():
            try:
                await self.ensure_group()
                while not self._stopping.is_set():
                    await self.process_once()
            except (RedisError, SQLAlchemyError, OSError) as exc:
                log.warning("usage_write_failed", error_type=type(exc).__name__)
            except Exception:  # a bug: still no reason to stop writing for good
                log.exception("usage_write_failed")
            self._recovering = True
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._stopping.wait(), self._settings.retry_s)

    def stop(self) -> None:
        """Make ``run`` return once the batch in progress is written and acknowledged.
        Waiting for new entries ends within ``block_s``."""
        self._stopping.set()

    # --- reading ------------------------------------------------------------------------

    async def _next_batch(self, *, block: bool) -> list[Entry]:
        batch = self._settings.batch
        if self._recovering:
            own = await self._read("0", block=False)
            if own:
                return own
            self._recovering = False
        # Entries another worker took and never acknowledged: it has died, or is stuck.
        reply = await self._redis.xautoclaim(
            self.stream,
            self.group,
            self.consumer,
            min_idle_time=int(self._settings.claim_idle_s * 1000),
            count=batch,
        )
        claimed = [_entry(item) for item in reply[1]]
        if claimed:
            log.info("usage_entries_reclaimed", count=len(claimed))
            return claimed
        return await self._read(">", block=block)

    async def _read(self, start: str, *, block: bool) -> list[Entry]:
        """``>``: entries never delivered to anyone. ``0``: this consumer's pending ones."""
        reply: Any = await self._redis.xreadgroup(
            self.group,
            self.consumer,
            {self.stream: start},
            count=self._settings.batch,
            block=int(self._settings.block_s * 1000) if block else None,
        )
        if not reply:
            return []
        [(_, items)] = reply
        return [_entry(item) for item in items]

    # --- writing ------------------------------------------------------------------------

    async def _handle(self, entries: Sequence[Entry]) -> None:
        events: list[tuple[Entry, UsageEvent]] = []
        rejected: list[_Rejected] = []
        for entry in entries:
            if not entry.fields:
                continue  # trimmed away: only the acknowledgement is left to do
            try:
                events.append((entry, UsageEvent.from_fields(entry.fields)))
            except (ValueError, TypeError) as exc:
                rejected.append(_Rejected(entry, f"unreadable: {exc}"))
        inserted, refused = await self._write(events)
        rejected += refused
        for item in rejected:
            await self._dead_letter(item)
        # Only now, with every row committed and every reject kept elsewhere.
        await self._ack([entry.id for entry in entries])
        duplicates = len(events) - len(refused) - inserted
        self.stats.batches += 1
        self.stats.inserted += inserted
        self.stats.duplicates += duplicates
        log.info(
            "usage_batch_written",
            entries=len(entries),
            inserted=inserted,
            duplicates=duplicates,
            dead_lettered=len(rejected),
        )

    async def _write(
        self, events: Sequence[tuple[Entry, UsageEvent]]
    ) -> tuple[int, list[_Rejected]]:
        """Insert the batch in one transaction. Returns the rows inserted (the rest were
        there already) and any events the table refused.

        If the table refuses the batch, its rows are tried one by one to find the
        culprits: the others are still written.
        """
        if not events:
            return 0, []
        try:
            return await self._insert([event for _, event in events]), []
        except _REFUSED:
            pass
        inserted, refused = 0, []
        for entry, event in events:
            try:
                inserted += await self._insert([event])
            except _REFUSED as exc:
                refused.append(_Rejected(entry, f"refused: {type(exc.orig).__name__}"))
        return inserted, refused

    async def _insert(self, events: Sequence[UsageEvent]) -> int:
        statement = (
            insert(UsageEventRow)
            .values([asdict(event) for event in events])
            .on_conflict_do_nothing(index_elements=["id"])
        )
        async with self._sessions.begin() as session:
            result = await session.execute(statement)
        return int(result.rowcount)  # type: ignore[attr-defined]

    async def _dead_letter(self, item: _Rejected) -> None:
        fields: dict[bytes | str, bytes | str] = {}
        for name, value in (item.entry.fields or {}).items():
            fields[name] = value
        fields["dead_letter_source_id"] = item.entry.id
        fields["dead_letter_reason"] = item.reason
        await self._redis.xadd(self._settings.dead_letter_stream, fields)  # type: ignore[arg-type]
        self.stats.dead_lettered += 1
        log.error("usage_event_dead_lettered", entry_id=item.entry.id, reason=item.reason)

    async def _ack(self, ids: Sequence[str]) -> None:
        await self._redis.xack(self.stream, self.group, *ids)


def _entry(item: tuple[bytes | str, dict[bytes, bytes] | None]) -> Entry:
    entry_id, fields = item
    return Entry(entry_id.decode() if isinstance(entry_id, bytes) else entry_id, fields)


# --- the process ------------------------------------------------------------------------


async def run_usage_worker(settings: Settings) -> None:
    """``gateway worker usage``: write usage, and roll it up, until SIGTERM or SIGINT;
    then finish the batch (and the rollup) in progress and exit."""
    usage = settings.usage
    worker = usage.worker
    # A blocking read holds the connection for up to block_s: the socket must allow it.
    redis_settings = settings.redis.model_copy(
        update={"socket_timeout_s": max(settings.redis.socket_timeout_s, worker.block_s + 5)}
    )
    redis = create_redis_client(redis_settings)
    engine = create_db_engine(settings.database)
    sessions = create_session_factory(engine)
    writer = UsageWriter(
        redis,
        sessions,
        stream=usage.stream,
        consumer=worker.consumer or socket.gethostname(),
        settings=worker,
    )
    rollup = UsageRollup(
        sessions, interval_s=worker.rollup_interval_s, lookback_days=worker.rollup_lookback_days
    )

    def stop() -> None:
        writer.stop()
        rollup.stop()

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        # Not on Windows: there, Ctrl+C cancels the run instead. Its batch is then not
        # acknowledged, and is written again (harmlessly) on the next start; a rollup's
        # transaction is rolled back, and the next one does its work.
        with contextlib.suppress(NotImplementedError):
            loop.add_signal_handler(sig, stop)
    log.info(
        "usage_worker_started",
        stream=writer.stream,
        group=writer.group,
        consumer=writer.consumer,
    )
    try:
        await asyncio.gather(writer.run(), rollup.run())
    finally:
        try:
            await engine.dispose()
        finally:
            await redis.aclose()
        log.info("usage_worker_stopped", **asdict(writer.stats))
