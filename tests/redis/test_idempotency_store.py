"""The idempotency Lua scripts on a real Redis: one claim per key, and only the claim's
holder can finish it."""

import asyncio

from redis.asyncio import Redis

from gateway.idempotency import RedisIdempotencyStore

KEY = "idem:tenant:k"


async def test_the_first_claim_wins_and_the_others_see_it(redis_client: Redis) -> None:
    store = RedisIdempotencyStore(redis_client)

    results = await asyncio.gather(
        *(store.claim(KEY, f"claim-{i}", ttl_ms=10_000) for i in range(20))
    )

    winners = [i for i, r in enumerate(results) if r is None]
    assert len(winners) == 1
    assert {r for r in results if r is not None} == {f"claim-{winners[0]}"}
    assert 0 < await redis_client.pttl(KEY) <= 10_000


async def test_finish_replaces_the_claim_with_the_answer(redis_client: Redis) -> None:
    store = RedisIdempotencyStore(redis_client)
    await store.claim(KEY, "mine", ttl_ms=10_000)

    assert await store.finish(KEY, "mine", "answer", ttl_ms=86_400_000) is True
    assert await redis_client.get(KEY) == b"answer"
    assert 10_000 < await redis_client.pttl(KEY) <= 86_400_000
    assert await store.claim(KEY, "retry", ttl_ms=10_000) == "answer"


async def test_finish_without_a_record_deletes_the_claim(redis_client: Redis) -> None:
    store = RedisIdempotencyStore(redis_client)
    await store.claim(KEY, "mine", ttl_ms=10_000)

    assert await store.finish(KEY, "mine", None, ttl_ms=0) is True
    assert await redis_client.exists(KEY) == 0
    assert await store.claim(KEY, "retry", ttl_ms=10_000) is None


async def test_only_the_claims_holder_can_finish_it(redis_client: Redis) -> None:
    store = RedisIdempotencyStore(redis_client)
    await store.claim(KEY, "theirs", ttl_ms=10_000)

    assert await store.finish(KEY, "mine", "answer", ttl_ms=10_000) is False
    assert await store.finish(KEY, "mine", None, ttl_ms=0) is False
    assert await redis_client.get(KEY) == b"theirs"


async def test_an_expired_claim_frees_the_key(redis_client: Redis) -> None:
    store = RedisIdempotencyStore(redis_client)
    await store.claim(KEY, "crashed", ttl_ms=50)
    await asyncio.sleep(0.1)

    assert await store.claim(KEY, "retry", ttl_ms=10_000) is None
    assert await store.finish(KEY, "crashed", "late answer", ttl_ms=10_000) is False
