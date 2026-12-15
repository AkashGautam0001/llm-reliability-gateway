"""LuaScript against a real Redis: EVALSHA, the NOSCRIPT reload, and script errors."""

import pytest
from redis.asyncio import Redis
from redis.exceptions import ResponseError

from gateway.redis import LuaScript

INCR_BY = LuaScript(
    "incr_by",
    "return redis.call('INCRBY', KEYS[1], ARGV[1])",
)


async def script_cached(client: Redis, script: LuaScript) -> bool:
    [exists] = await client.script_exists(script.sha)
    return bool(exists)


async def test_digest_is_the_one_redis_computes(redis_client: Redis) -> None:
    assert await redis_client.script_load(INCR_BY.source) == INCR_BY.sha


async def test_first_call_loads_the_script_then_runs_it(redis_client: Redis) -> None:
    assert not await script_cached(redis_client, INCR_BY)

    assert await INCR_BY(redis_client, keys=["n"], args=[5]) == 5

    assert await script_cached(redis_client, INCR_BY)
    assert await INCR_BY(redis_client, keys=["n"], args=[2]) == 7


async def test_reloads_after_redis_forgets_its_scripts(redis_client: Redis) -> None:
    """What a Redis restart or failover does to the script cache."""
    await INCR_BY(redis_client, keys=["n"], args=[1])
    await redis_client.script_flush()

    assert await INCR_BY(redis_client, keys=["n"], args=[1]) == 2


async def test_keys_and_args_reach_the_script_in_order(redis_client: Redis) -> None:
    echo = LuaScript("echo", "return {KEYS[1], KEYS[2], ARGV[1], ARGV[2], ARGV[3]}")

    result = await echo(redis_client, keys=["a", "b"], args=["x", 2, 1.5])

    assert result == [b"a", b"b", b"x", b"2", b"1.5"]


async def test_an_error_in_the_script_is_raised(redis_client: Redis) -> None:
    await redis_client.set("n", "not a number")

    with pytest.raises(ResponseError, match="not an integer"):
        await INCR_BY(redis_client, keys=["n"], args=[1])
