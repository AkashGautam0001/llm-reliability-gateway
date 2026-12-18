"""The usage writer against a real Redis stream and a real PostgreSQL: batches written and
acknowledged, and, whenever a worker dies (before its commit or after it, before its
acknowledgement), no event lost and none written twice."""

import asyncio
import dataclasses
import uuid
from collections.abc import Sequence
from typing import Any

import pytest
from pydantic import SecretStr
from redis.asyncio import Redis
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from gateway.db import UsageEvent as UsageEventRow
from gateway.settings import (
    DatabaseSettings,
    RedisSettings,
    Settings,
    UsageSettings,
    UsageWorkerSettings,
)
from gateway.usage import UsageEvent
from gateway.usage.worker import UsageWriter, run_usage_worker
from tests.db.conftest import engine_for
from tests.redis.conftest import redis_client, redis_container, redis_settings  # noqa: F401
from tests.unit.test_usage_events import EVENT

STREAM = "usage:events"
DEAD = "usage:events:dead"
GROUP = "usage-writer"
SETTINGS = UsageWorkerSettings(
    batch=10, block_s=0.1, claim_idle_s=0.2, retry_s=0.05, dead_letter_stream=DEAD
)


def new_event(**changes: Any) -> UsageEvent:
    return dataclasses.replace(EVENT, id=uuid.uuid4(), **changes)


async def publish(redis: Redis, count: int) -> list[UsageEvent]:
    events = [new_event() for _ in range(count)]
    for event in events:
        await redis.xadd(STREAM, event.to_fields())  # type: ignore[arg-type]
    return events


def writer(
    redis: Redis,
    sessions: async_sessionmaker[AsyncSession],
    consumer: str = "worker-1",
    cls: type[UsageWriter] = UsageWriter,
    **settings: Any,
) -> UsageWriter:
    return cls(
        redis,
        sessions,
        stream=STREAM,
        consumer=consumer,
        settings=SETTINGS.model_copy(update=settings),
    )


async def drain(usage: UsageWriter) -> None:
    """Process until the stream has nothing more for this worker."""
    await usage.ensure_group()
    while await usage.process_once(block=False):
        pass


async def rows(sessions: async_sessionmaker[AsyncSession]) -> list[uuid.UUID]:
    async with sessions() as session:
        return list(await session.scalars(select(UsageEventRow.id)))


async def pending(redis: Redis) -> int:
    summary: Any = await redis.xpending(STREAM, GROUP)
    return int(summary["pending"])


def ids(events: Sequence[UsageEvent]) -> set[uuid.UUID]:
    return {event.id for event in events}


# --- the normal path ---------------------------------------------------------------------


async def test_events_are_written_in_batches_and_acknowledged(
    redis_client: Redis,  # noqa: F811
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    events = await publish(redis_client, 25)
    usage = writer(redis_client, sessions)

    await drain(usage)

    assert set(await rows(sessions)) == ids(events)
    assert (usage.stats.batches, usage.stats.inserted, usage.stats.duplicates) == (3, 25, 0)
    assert await pending(redis_client) == 0


async def test_a_row_holds_the_event_exactly(
    redis_client: Redis,  # noqa: F811
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    [event] = await publish(redis_client, 1)

    await drain(writer(redis_client, sessions))

    async with sessions() as session:
        row = await session.get_one(UsageEventRow, event.id)
    assert {f.name: getattr(row, f.name) for f in dataclasses.fields(event)} == (
        dataclasses.asdict(event)
    )


async def test_events_published_before_any_worker_ran_are_written(
    redis_client: Redis,  # noqa: F811
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    early = await publish(redis_client, 3)  # the stream exists; the group doesn't yet

    await drain(writer(redis_client, sessions))

    assert set(await rows(sessions)) == ids(early)


async def test_a_batch_delivered_again_is_not_written_twice(
    redis_client: Redis,  # noqa: F811
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    events = await publish(redis_client, 5)
    usage = writer(redis_client, sessions)
    await drain(usage)

    await redis_client.xgroup_setid(STREAM, GROUP, id="0")  # deliver everything again
    await drain(usage)

    assert sorted(await rows(sessions)) == sorted(ids(events))
    assert (usage.stats.inserted, usage.stats.duplicates) == (5, 5)


async def test_two_workers_share_the_stream_without_overlap(
    redis_client: Redis,  # noqa: F811
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    events = await publish(redis_client, 40)
    first, second = writer(redis_client, sessions, "a"), writer(redis_client, sessions, "b")

    await asyncio.gather(drain(first), drain(second))

    assert sorted(await rows(sessions)) == sorted(ids(events))
    assert first.stats.inserted + second.stats.inserted == 40
    assert first.stats.duplicates == second.stats.duplicates == 0


# --- a worker that dies ------------------------------------------------------------------


class DiesBeforeAck(UsageWriter):
    """Commits its batch, then hangs instead of acknowledging it, until cancelled: a
    process killed between the two."""

    committed = asyncio.Event()

    async def _ack(self, ids: Sequence[str]) -> None:
        type(self).committed.set()
        await asyncio.Event().wait()


class DiesBeforeCommit(UsageWriter):
    """Hangs before its insert, until cancelled: killed with the batch read, unwritten."""

    reading = asyncio.Event()

    async def _insert(self, events: Sequence[UsageEvent]) -> int:
        type(self).reading.set()
        await asyncio.Event().wait()
        raise AssertionError  # pragma: no cover


async def kill(task: asyncio.Task[Any]) -> None:
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


async def test_killed_after_its_commit_then_restarted_nothing_is_written_twice(
    redis_client: Redis,  # noqa: F811
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    DiesBeforeAck.committed = asyncio.Event()
    events = await publish(redis_client, 25)
    doomed = writer(redis_client, sessions, cls=DiesBeforeAck)
    task = asyncio.create_task(drain(doomed))
    await asyncio.wait_for(DiesBeforeAck.committed.wait(), 5)
    await kill(task)
    assert len(await rows(sessions)) == 10  # the first batch, written but unacknowledged
    assert await pending(redis_client) == 10

    later = await publish(redis_client, 5)  # traffic goes on while it is down
    restarted = writer(redis_client, sessions)  # same consumer: its own pending first
    await drain(restarted)

    assert sorted(await rows(sessions)) == sorted(ids(events) | ids(later))
    assert restarted.stats.duplicates == 10
    assert await pending(redis_client) == 0


async def test_killed_before_its_commit_another_worker_takes_the_batch_over(
    redis_client: Redis,  # noqa: F811
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    DiesBeforeCommit.reading = asyncio.Event()
    events = await publish(redis_client, 8)
    doomed = writer(redis_client, sessions, "dead", cls=DiesBeforeCommit)
    task = asyncio.create_task(drain(doomed))
    await asyncio.wait_for(DiesBeforeCommit.reading.wait(), 5)
    await kill(task)
    assert await rows(sessions) == []
    assert await pending(redis_client) == 8  # delivered to "dead", never acknowledged

    other = writer(redis_client, sessions, "alive")
    await asyncio.sleep(SETTINGS.claim_idle_s)  # until they count as abandoned
    await drain(other)

    assert sorted(await rows(sessions)) == sorted(ids(events))
    assert await pending(redis_client) == 0


async def test_with_the_database_down_nothing_is_acknowledged_until_it_returns(
    redis_client: Redis,  # noqa: F811
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    events = await publish(redis_client, 4)
    nowhere = engine_for("postgresql+asyncpg://u:p@127.0.0.1:1/none")
    broken = writer(redis_client, async_sessionmaker(nowhere))
    await broken.ensure_group()

    with pytest.raises((OSError, SQLAlchemyError)):
        await broken.process_once(block=False)
    await nowhere.dispose()
    assert await pending(redis_client) == 4

    await drain(writer(redis_client, sessions))  # same consumer, database back
    assert sorted(await rows(sessions)) == sorted(ids(events))


# --- entries that can't be written -------------------------------------------------------


async def test_bad_entries_are_dead_lettered_and_the_rest_written(
    redis_client: Redis,  # noqa: F811
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    good = await publish(redis_client, 3)
    await redis_client.xadd(STREAM, {"v": "1", "junk": "x"})  # not a usage event
    refused = new_event(input_tokens=1, cached_input_tokens=5)  # breaks a CHECK
    await redis_client.xadd(STREAM, refused.to_fields())  # type: ignore[arg-type]
    good += await publish(redis_client, 2)
    usage = writer(redis_client, sessions)

    await drain(usage)

    assert sorted(await rows(sessions)) == sorted(ids(good))
    dead = await redis_client.xrange(DEAD)
    reasons = sorted(fields[b"dead_letter_reason"].decode() for _, fields in dead)
    assert reasons == ["refused: CheckViolationError", "unreadable: usage event without 'id'"]
    assert usage.stats.dead_lettered == 2
    assert await pending(redis_client) == 0


async def test_an_entry_trimmed_while_pending_is_just_acknowledged(
    redis_client: Redis,  # noqa: F811
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    DiesBeforeCommit.reading = asyncio.Event()
    await publish(redis_client, 2)
    task = asyncio.create_task(drain(writer(redis_client, sessions, cls=DiesBeforeCommit)))
    await asyncio.wait_for(DiesBeforeCommit.reading.wait(), 5)
    await kill(task)
    for entry_id, _ in await redis_client.xrange(STREAM):
        await redis_client.xdel(STREAM, entry_id)  # as MAXLEN trimming would

    await drain(writer(redis_client, sessions))

    assert await rows(sessions) == []
    assert await pending(redis_client) == 0


# --- running until stopped ----------------------------------------------------------------


class Notifying(UsageWriter):
    """Signals each batch it acknowledges."""

    acked = asyncio.Event()

    async def _ack(self, ids: Sequence[str]) -> None:
        await super()._ack(ids)
        type(self).acked.set()


async def test_run_writes_as_events_arrive_and_stops_when_asked(
    redis_client: Redis,  # noqa: F811
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    Notifying.acked = asyncio.Event()
    usage = writer(redis_client, sessions, cls=Notifying)
    task = asyncio.create_task(usage.run())
    events = [new_event() for _ in range(3)]
    async with redis_client.pipeline(transaction=True) as pipe:  # all three in one read
        for event in events:
            pipe.xadd(STREAM, event.to_fields())  # type: ignore[arg-type]
        await pipe.execute()

    await asyncio.wait_for(Notifying.acked.wait(), 5)
    usage.stop()
    await asyncio.wait_for(task, SETTINGS.block_s + 2)  # ends within a read's wait

    assert sorted(await rows(sessions)) == sorted(ids(events))


async def test_the_worker_process_writes_with_its_own_clients_until_cancelled(
    migrated_dsn: str,
    redis_settings: RedisSettings,  # noqa: F811
    redis_client: Redis,  # noqa: F811
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    settings = Settings(
        _env_file=None,
        env="test",
        database=DatabaseSettings(dsn=SecretStr(migrated_dsn)),
        redis=redis_settings,
        usage=UsageSettings(worker=SETTINGS),
    )
    events = await publish(redis_client, 3)
    task = asyncio.create_task(run_usage_worker(settings))

    async def written() -> list[uuid.UUID]:
        while len(found := await rows(sessions)) < len(events):  # noqa: ASYNC110
            await asyncio.sleep(0.05)
        return found

    found = await asyncio.wait_for(written(), 10)
    await kill(task)  # Ctrl+C on Windows; its clients are still closed

    assert sorted(found) == sorted(ids(events))


async def test_run_outlasts_a_database_outage(
    redis_client: Redis,  # noqa: F811
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    Notifying.acked = asyncio.Event()
    events = await publish(redis_client, 4)
    nowhere = engine_for("postgresql+asyncpg://u:p@127.0.0.1:1/none")
    usage = writer(redis_client, async_sessionmaker(nowhere), cls=Notifying)
    task = asyncio.create_task(usage.run())
    await asyncio.sleep(SETTINGS.retry_s * 4)  # several failed rounds
    assert not task.done()
    assert await pending(redis_client) == 4

    usage._sessions = sessions  # the database is back
    await asyncio.wait_for(Notifying.acked.wait(), 5)
    usage.stop()
    await asyncio.wait_for(task, SETTINGS.block_s + 2)
    await nowhere.dispose()

    assert sorted(await rows(sessions)) == sorted(ids(events))
