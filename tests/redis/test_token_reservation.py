"""Tokens per minute against a real Redis: reserve on an estimate, settle to the real count.

The property that matters: whatever was reserved, once settled the bucket has been
charged exactly the tokens the provider reported.
"""

from collections.abc import AsyncIterator

import httpx2
import pytest
from fastapi import FastAPI
from redis.asyncio import Redis

from gateway.api.dependencies import get_authenticator, get_providers
from gateway.auth.authenticator import Authenticator
from gateway.domain import ErrorCategory, ProviderError
from gateway.limits import Bucket, RateLimiter
from gateway.main import create_app
from gateway.settings import RateLimitSettings, RedisSettings, Settings
from tests.fakes import FakeKeyStore, FakeProvider

# Refills so slowly (a token every ~17 minutes) that no test sees it move.
SLOW = 0.001


@pytest.fixture
def limiter(redis_client: Redis) -> RateLimiter:
    return RateLimiter(redis_client)


async def tokens_in(redis_client: Redis, bucket_key: str) -> float:
    value = await redis_client.hget(bucket_key, "tokens")
    assert value is not None
    return float(value)


# --- the limiter --------------------------------------------------------------------------------


async def test_reservation_and_refund_reconcile_to_actual_usage(
    limiter: RateLimiter, redis_client: Redis
) -> None:
    bucket = Bucket(key="rl:a:tok", capacity=1000, refill_per_s=SLOW)

    decision, reservation = await limiter.reserve(bucket, 300)  # prompt + max_tokens
    assert reservation is not None
    assert decision.remaining == 700
    await reservation.settle(120)  # the provider counted 120

    assert await tokens_in(redis_client, bucket.key) == pytest.approx(880, abs=0.1)


async def test_an_overrun_is_charged_as_debt_that_refuses_until_repaid(
    limiter: RateLimiter, redis_client: Redis
) -> None:
    bucket = Bucket(key="rl:a:tok", capacity=100, refill_per_s=10.0)

    _, reservation = await limiter.reserve(bucket, 100)
    assert reservation is not None
    await reservation.settle(250)  # 150 more than reserved
    refused = await limiter.acquire(bucket, 1)

    assert await tokens_in(redis_client, bucket.key) == pytest.approx(-150, abs=1)
    assert not refused.allowed
    assert refused.remaining == 0  # never reported as negative
    assert 14.9 < refused.retry_after_s <= 15.1  # 151 tokens at 10 a second


async def test_a_refund_never_lifts_the_bucket_past_its_capacity(
    limiter: RateLimiter, redis_client: Redis
) -> None:
    bucket = Bucket(key="rl:a:tok", capacity=100, refill_per_s=SLOW)
    _, reservation = await limiter.reserve(bucket, 50)
    assert reservation is not None

    assert await limiter.adjust(bucket, 1000) == 100
    assert await tokens_in(redis_client, bucket.key) == 100


async def test_a_refund_to_an_expired_bucket_leaves_it_full(
    limiter: RateLimiter, redis_client: Redis
) -> None:
    bucket = Bucket(key="rl:a:tok", capacity=100, refill_per_s=SLOW)
    _, reservation = await limiter.reserve(bucket, 50)
    assert reservation is not None
    await redis_client.delete(bucket.key)  # expired while the call ran

    await reservation.settle(10)

    assert await tokens_in(redis_client, bucket.key) == 100
    assert await redis_client.pttl(bucket.key) > 0  # and it still expires


# --- through the app ------------------------------------------------------------------------------

URL = "/v1/chat/completions"
TPM = 60  # one token a second: settled counts are exact to within a token


@pytest.fixture
def settings(redis_settings: RedisSettings) -> Settings:
    return Settings(
        _env_file=None,
        env="test",
        redis=redis_settings,
        rate_limit=RateLimitSettings(enabled=True, default_rpm=100, default_tpm=TPM),
    )


@pytest.fixture
def provider() -> FakeProvider:
    return FakeProvider()  # reports 5 + 4 = 9 tokens, streamed or not


@pytest.fixture
async def client(
    settings: Settings, provider: FakeProvider, redis_client: Redis
) -> AsyncIterator[httpx2.AsyncClient]:
    app: FastAPI = create_app(settings)
    store = FakeKeyStore()
    authenticator = Authenticator(store, settings.auth, env=settings.env)
    app.dependency_overrides[get_authenticator] = lambda: authenticator
    app.dependency_overrides[get_providers] = lambda: {"mock": provider}
    plain, _ = store.issue(settings.auth.key_pepper)
    transport = httpx2.ASGITransport(app=app)
    async with (
        app.router.lifespan_context(app),
        httpx2.AsyncClient(
            transport=transport,
            base_url="http://testserver",
            headers={"Authorization": f"Bearer {plain}"},
        ) as client,
    ):
        yield client


def chat(max_tokens: int, *, stream: bool = False) -> dict[str, object]:
    return {
        "model": "fast",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": max_tokens,
        "stream": stream,
    }


async def token_bucket(redis_client: Redis) -> float:
    keys = [key async for key in redis_client.scan_iter(match="rl:*:tok")]
    assert len(keys) == 1
    return await tokens_in(redis_client, keys[0])


@pytest.mark.parametrize("stream", [False, True])
async def test_a_served_request_is_charged_its_reported_usage(
    client: httpx2.AsyncClient, redis_client: Redis, stream: bool
) -> None:
    response = await client.post(URL, json=chat(40, stream=stream))

    assert response.status_code == 200
    # It reserved its prompt and 40 for the reply; it is charged the 9 it used.
    assert await token_bucket(redis_client) == pytest.approx(TPM - 9, abs=1)


async def test_refunds_make_room_for_the_next_request(client: httpx2.AsyncClient) -> None:
    # Each reserves well over half the minute's tokens. Without the refund of what the
    # first didn't use, the second would be refused.
    first = await client.post(URL, json=chat(40))
    second = await client.post(URL, json=chat(40))

    assert [first.status_code, second.status_code] == [200, 200]


async def test_a_request_over_the_remaining_tokens_is_refused(
    client: httpx2.AsyncClient, provider: FakeProvider
) -> None:
    await client.post(URL, json=chat(40))  # leaves ~51

    refused = await client.post(URL, json=chat(55))

    assert refused.status_code == 429
    error = refused.json()["error"]
    assert error["code"] == "rate_limited"
    assert error["message"] == f"Rate limit reached: {TPM} tokens per minute for this API key."
    assert int(refused.headers["retry-after"]) >= 1
    assert len(provider.calls) == 1  # the refused request never went upstream


async def test_a_failed_call_releases_its_whole_reservation(
    client: httpx2.AsyncClient, provider: FakeProvider, redis_client: Redis
) -> None:
    provider.error = ProviderError(ErrorCategory.BAD_REQUEST, "nope", provider="fake")

    response = await client.post(URL, json=chat(40))

    assert response.status_code >= 400
    assert await token_bucket(redis_client) == pytest.approx(TPM, abs=1)
