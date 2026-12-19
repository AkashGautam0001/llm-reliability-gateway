"""The usage pipeline's lag, read from a real stream and consumer group."""

from redis.asyncio import Redis

from gateway.usage.lag import pipeline_lag_s

STREAM, GROUP = "usage:events", "writers"


async def lag(client: Redis) -> float:
    return await pipeline_lag_s(client, stream=STREAM, group=GROUP)


async def add(client: Redis, *, age_s: int) -> str:
    """An entry published ``age_s`` ago, on Redis's clock."""
    seconds, _ = await client.time()
    entry_id = f"{(seconds - age_s) * 1000}-0"
    await client.xadd(STREAM, {"n": "1"}, id=entry_id)
    return entry_id


async def test_nothing_published_is_no_lag(redis_client: Redis) -> None:
    assert await lag(redis_client) == 0


async def test_without_a_worker_the_lag_is_the_age_of_the_first_event(redis_client: Redis) -> None:
    await add(redis_client, age_s=100)
    await add(redis_client, age_s=5)

    assert 100 <= await lag(redis_client) < 110


async def test_the_lag_follows_the_oldest_event_not_acknowledged(redis_client: Redis) -> None:
    await redis_client.xgroup_create(STREAM, GROUP, id="0", mkstream=True)
    assert await lag(redis_client) == 0  # a group, and nothing in the stream
    first = await add(redis_client, age_s=100)
    second = await add(redis_client, age_s=50)
    await add(redis_client, age_s=10)

    await redis_client.xreadgroup(GROUP, "w1", {STREAM: ">"}, count=2)
    assert 100 <= await lag(redis_client) < 110  # read, but not written yet

    await redis_client.xack(STREAM, GROUP, first)
    assert 50 <= await lag(redis_client) < 60
    await redis_client.xack(STREAM, GROUP, second)
    assert 10 <= await lag(redis_client) < 20  # the one nobody has read

    await redis_client.xreadgroup(GROUP, "w1", {STREAM: ">"})
    await redis_client.xack(STREAM, GROUP, *[e for e, _ in await redis_client.xrange(STREAM)])
    assert await lag(redis_client) == 0


async def test_another_groups_progress_does_not_count(redis_client: Redis) -> None:
    await add(redis_client, age_s=30)
    await redis_client.xgroup_create(STREAM, "other", id="$")

    assert 30 <= await lag(redis_client) < 40
