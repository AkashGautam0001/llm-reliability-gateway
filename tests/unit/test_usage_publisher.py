"""``RedisUsagePublisher`` against a stand-in client: publishing never waits for Redis or
raises, failures are counted, the backlog is capped, and shutdown drains or cancels."""

import asyncio
import dataclasses
import uuid
from typing import Any

import pytest
from redis.exceptions import ConnectionError as RedisConnectionError

from gateway.usage import RedisUsagePublisher, UsageEvent
from tests.unit.test_usage_events import EVENT


class FakeRedis:
    """Records each XADD. ``gate`` holds every XADD until set; ``error`` makes them fail."""

    def __init__(self) -> None:
        self.added: list[tuple[str, dict[str, str], dict[str, Any]]] = []
        self.gate = asyncio.Event()
        self.gate.set()
        self.error: Exception | None = None

    async def xadd(self, name: str, fields: dict[str, str], **options: Any) -> bytes:
        await self.gate.wait()
        if self.error is not None:
            raise self.error
        self.added.append((name, fields, options))
        return b"1-0"


def publisher(redis: FakeRedis, *, max_pending: int = 100) -> RedisUsagePublisher:
    return RedisUsagePublisher(
        redis,  # type: ignore[arg-type]
        stream="usage:events",
        max_len=5000,
        max_pending=max_pending,
    )


def event() -> UsageEvent:
    return dataclasses.replace(EVENT, id=uuid.uuid4())


async def test_an_event_is_added_to_the_stream_trimmed_approximately() -> None:
    redis = FakeRedis()
    usage = publisher(redis)

    usage.publish(EVENT)
    await usage.drain()

    [(name, fields, options)] = redis.added
    assert name == "usage:events"
    assert UsageEvent.from_fields(fields) == EVENT
    assert options == {"maxlen": 5000, "approximate": True}
    assert (usage.stats.published, usage.stats.failed, usage.pending) == (1, 0, 0)


async def test_publish_returns_before_redis_answers() -> None:
    redis = FakeRedis()
    redis.gate.clear()  # Redis is slow
    usage = publisher(redis)

    usage.publish(EVENT)  # synchronous: nothing to await

    assert usage.pending == 1
    assert redis.added == []
    redis.gate.set()
    await usage.drain()
    assert len(redis.added) == 1


@pytest.mark.parametrize("error", [RedisConnectionError("down"), RuntimeError("bug")])
async def test_a_failed_send_is_counted_and_logged_never_raised(
    error: Exception, caplog: pytest.LogCaptureFixture
) -> None:
    redis = FakeRedis()
    redis.error = error
    usage = publisher(redis)

    usage.publish(EVENT)
    await usage.drain()

    assert (usage.stats.published, usage.stats.failed) == (0, 1)
    assert "usage_publish_failed" in caplog.text
    assert type(error).__name__ in caplog.text


async def test_past_the_backlog_cap_events_are_dropped() -> None:
    redis = FakeRedis()
    redis.gate.clear()
    usage = publisher(redis, max_pending=3)

    for _ in range(5):
        usage.publish(event())

    assert (usage.pending, usage.stats.dropped) == (3, 2)
    redis.gate.set()
    await usage.drain()
    assert (len(redis.added), usage.stats.published) == (3, 3)


async def test_close_waits_for_sends_in_progress() -> None:
    redis = FakeRedis()
    redis.gate.clear()
    usage = publisher(redis)
    usage.publish(EVENT)

    asyncio.get_running_loop().call_later(0.05, redis.gate.set)
    await usage.aclose(timeout_s=5)

    assert (len(redis.added), usage.pending) == (1, 0)


async def test_close_cancels_sends_that_outlast_the_timeout() -> None:
    redis = FakeRedis()
    redis.gate.clear()  # never answers
    usage = publisher(redis)
    usage.publish(EVENT)

    await usage.aclose(timeout_s=0.05)

    assert (usage.pending, usage.stats.failed, redis.added) == (0, 1, [])
