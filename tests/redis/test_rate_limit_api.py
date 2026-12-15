"""Rate limiting through the real app: real keys, a real Redis, the 429 a client sees."""

from collections.abc import AsyncIterator

import httpx2
import pytest
from fastapi import FastAPI
from redis.asyncio import Redis

from gateway.api.dependencies import get_authenticator, get_providers
from gateway.auth.authenticator import Authenticator
from gateway.main import create_app
from gateway.settings import RateLimitSettings, RedisSettings, Settings
from tests.fakes import FakeKeyStore, FakeProvider

URL = "/v1/chat/completions"
CHAT = {"model": "fast", "messages": [{"role": "user", "content": "hi"}]}
DEFAULT_RPM = 4


@pytest.fixture
def settings(redis_settings: RedisSettings, request: pytest.FixtureRequest) -> Settings:
    """Parametrize indirectly with a number to set the tokens per minute."""
    tpm: int = getattr(request, "param", RateLimitSettings().default_tpm)
    return Settings(
        _env_file=None,
        env="test",
        redis=redis_settings,
        rate_limit=RateLimitSettings(enabled=True, default_rpm=DEFAULT_RPM, default_tpm=tpm),
    )


@pytest.fixture
def store() -> FakeKeyStore:
    return FakeKeyStore()


@pytest.fixture
def provider() -> FakeProvider:
    return FakeProvider()


@pytest.fixture
async def client(
    settings: Settings, store: FakeKeyStore, provider: FakeProvider, redis_client: Redis
) -> AsyncIterator[httpx2.AsyncClient]:
    """The app with real authentication (on a fake key store) and an emptied Redis."""
    app: FastAPI = create_app(settings)
    authenticator = Authenticator(store, settings.auth, env=settings.env)
    app.dependency_overrides[get_authenticator] = lambda: authenticator
    app.dependency_overrides[get_providers] = lambda: {"mock": provider}
    transport = httpx2.ASGITransport(app=app)
    async with (
        app.router.lifespan_context(app),
        httpx2.AsyncClient(transport=transport, base_url="http://testserver") as client,
    ):
        yield client


def key(settings: Settings, store: FakeKeyStore, rpm: int | None = None) -> dict[str, str]:
    plain, _ = store.issue(settings.auth.key_pepper, rpm_limit=rpm)
    return {"Authorization": f"Bearer {plain}"}


async def test_a_key_gets_its_burst_then_429(
    client: httpx2.AsyncClient, settings: Settings, store: FakeKeyStore, provider: FakeProvider
) -> None:
    headers = key(settings, store, rpm=3)

    statuses = [(await client.post(URL, json=CHAT, headers=headers)).status_code for _ in range(3)]
    refused = await client.post(URL, json=CHAT, headers=headers)

    assert statuses == [200, 200, 200]
    assert refused.status_code == 429
    error = refused.json()["error"]
    assert error["code"] == "rate_limited"
    assert error["type"] == "rate_limit_error"
    assert error["message"] == "Rate limit reached: 3 requests per minute for this API key."
    assert refused.headers["retry-after"] == "20"  # 3 a minute: one token every 20 s
    assert refused.headers["x-should-retry"] == "true"
    assert len(provider.calls) == 3  # the refused request never went upstream


async def test_a_key_without_its_own_limit_gets_the_default(
    client: httpx2.AsyncClient, settings: Settings, store: FakeKeyStore
) -> None:
    headers = key(settings, store)

    statuses = [
        (await client.post(URL, json=CHAT, headers=headers)).status_code
        for _ in range(DEFAULT_RPM + 1)
    ]

    assert statuses == [200] * DEFAULT_RPM + [429]


async def test_one_key_being_throttled_leaves_others_alone(
    client: httpx2.AsyncClient, settings: Settings, store: FakeKeyStore
) -> None:
    greedy, polite = key(settings, store, rpm=1), key(settings, store, rpm=1)
    await client.post(URL, json=CHAT, headers=greedy)
    assert (await client.post(URL, json=CHAT, headers=greedy)).status_code == 429

    assert (await client.post(URL, json=CHAT, headers=polite)).status_code == 200


async def test_authentication_comes_first(client: httpx2.AsyncClient, redis_client: Redis) -> None:
    """An anonymous request is refused before it can touch any bucket."""
    response = await client.post(URL, json=CHAT)

    assert response.status_code == 401
    assert await redis_client.keys("rl:*") == []


async def test_listing_models_is_not_rate_limited(
    client: httpx2.AsyncClient, settings: Settings, store: FakeKeyStore
) -> None:
    headers = key(settings, store, rpm=1)

    statuses = [(await client.get("/v1/models", headers=headers)).status_code for _ in range(3)]

    assert statuses == [200, 200, 200]


# --- rate-limit headers -----------------------------------------------------------------------

TOKEN_HEADERS = ("x-ratelimit-limit-tokens", "x-ratelimit-remaining-tokens")


async def test_a_served_request_says_where_the_key_stands(
    client: httpx2.AsyncClient, settings: Settings, store: FakeKeyStore
) -> None:
    response = await client.post(URL, json=CHAT, headers=key(settings, store, rpm=3))

    assert response.status_code == 200
    assert response.headers["x-ratelimit-limit"] == "3"
    assert response.headers["x-ratelimit-remaining"] == "2"
    assert response.headers["x-ratelimit-reset"] == "20"  # one request back in 20 s
    assert "retry-after" not in response.headers
    tpm = settings.rate_limit.default_tpm
    assert response.headers["x-ratelimit-limit-tokens"] == str(tpm)
    # After the refund: charged the 9 tokens it used (plus a moment's refill back).
    assert tpm - 9 <= int(response.headers["x-ratelimit-remaining-tokens"]) <= tpm
    assert int(response.headers["x-ratelimit-reset-tokens"]) <= 1


async def test_a_refused_request_says_when_to_come_back(
    client: httpx2.AsyncClient, settings: Settings, store: FakeKeyStore
) -> None:
    headers = key(settings, store, rpm=3)
    for _ in range(3):
        await client.post(URL, json=CHAT, headers=headers)

    refused = await client.post(URL, json=CHAT, headers=headers)

    assert refused.status_code == 429
    assert refused.json()["error"]["code"] == "rate_limited"
    assert refused.headers["retry-after"] == "20"
    assert refused.headers["x-ratelimit-limit"] == "3"
    assert refused.headers["x-ratelimit-remaining"] == "0"
    assert refused.headers["x-ratelimit-reset"] == "60"  # empty: a minute to be full
    # Refused before the body was looked at: no token bucket was touched.
    assert not any(name in refused.headers for name in TOKEN_HEADERS)


@pytest.mark.parametrize("settings", [100], indirect=True)
async def test_a_refusal_for_tokens_reports_the_token_bucket(
    client: httpx2.AsyncClient, settings: Settings, store: FakeKeyStore
) -> None:
    big = {**CHAT, "max_tokens": 80}  # with the prompt, most of the 100
    headers = key(settings, store)
    await client.post(URL, json=big, headers=headers)  # charged 9, leaves ~91

    refused = await client.post(URL, json={**CHAT, "max_tokens": 95}, headers=headers)

    assert refused.status_code == 429
    assert refused.json()["error"]["message"] == (
        "Rate limit reached: 100 tokens per minute for this API key."
    )
    assert refused.headers["x-ratelimit-limit-tokens"] == "100"
    assert int(refused.headers["x-ratelimit-remaining-tokens"]) < 100
    assert int(refused.headers["retry-after"]) >= 1
    # The request bucket admitted it: its headers say so, alongside the token refusal.
    assert refused.headers["x-ratelimit-remaining"] == str(DEFAULT_RPM - 2)


async def test_a_stream_carries_the_headers_too(
    client: httpx2.AsyncClient, settings: Settings, store: FakeKeyStore
) -> None:
    response = await client.post(
        URL, json={**CHAT, "stream": True}, headers=key(settings, store, rpm=3)
    )

    assert response.status_code == 200
    assert response.headers["x-ratelimit-remaining"] == "2"
    # Sent before the stream ran: the token count is the one after the reservation.
    assert "x-ratelimit-remaining-tokens" in response.headers
