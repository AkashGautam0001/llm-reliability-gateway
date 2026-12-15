"""Rate limiting without Redis: buckets, settings, wiring, and the fail-open policy."""

import logging
import socket
import uuid
from collections.abc import AsyncIterator

import httpx2
import pytest
from fastapi import FastAPI
from pydantic import SecretStr, ValidationError

from gateway.admin import service
from gateway.admin.service import AdminError
from gateway.api.dependencies import get_providers
from gateway.limits import Bucket, RateLimiter
from gateway.limits.rate_limiter import TOKEN_BUCKET
from gateway.main import create_app
from gateway.settings import RateLimitSettings, RedisSettings, Settings
from tests.conftest import skip_auth
from tests.fakes import FakeProvider

CHAT = {"model": "fast", "messages": [{"role": "user", "content": "hi"}]}


# --- buckets ----------------------------------------------------------------------------------


def test_a_key_bucket_holds_a_minute_and_refills_over_one() -> None:
    key_id = uuid.UUID(int=7)

    bucket = Bucket.requests_per_minute(key_id, 120)

    assert bucket == Bucket(key=f"rl:{key_id}:req", capacity=120, refill_per_s=2.0)


@pytest.mark.parametrize(("capacity", "refill"), [(0, 1.0), (1, 0.0), (1, -1.0)])
def test_a_bucket_that_could_never_admit_is_refused(capacity: int, refill: float) -> None:
    with pytest.raises(ValueError, match="capacity >= 1 and a positive refill"):
        Bucket(key="k", capacity=capacity, refill_per_s=refill)


@pytest.mark.parametrize("cost", [0, 4])
async def test_a_cost_the_bucket_can_never_hold_is_refused(cost: int) -> None:
    limiter = RateLimiter(client=None)  # type: ignore[arg-type]  # refused before any call

    with pytest.raises(ValueError, match="between 1 and the bucket's capacity"):
        await limiter.acquire(Bucket(key="k", capacity=3, refill_per_s=1.0), cost=cost)


def test_the_script_ships_with_the_package() -> None:
    assert "redis.call('TIME')" in TOKEN_BUCKET.source


# --- settings and keys ------------------------------------------------------------------------


def test_rate_limiting_is_on_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GATEWAY_RATE_LIMIT__ENABLED")  # set for every test by conftest

    assert Settings(_env_file=None).rate_limit == RateLimitSettings(enabled=True, default_rpm=600)


def test_default_rpm_must_be_positive(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GATEWAY_RATE_LIMIT__DEFAULT_RPM", "0")

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


async def test_a_key_rpm_below_one_is_refused_before_touching_the_database() -> None:
    with pytest.raises(AdminError, match="at least 1"):
        await service.create_key(
            None,  # type: ignore[arg-type]
            tenant_name="acme",
            name="ci",
            all_aliases=True,
            rpm_limit=0,
            env="test",
            pepper=SecretStr("p"),
            actor="cli:test",
        )


# --- wiring -----------------------------------------------------------------------------------


def closed_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port: int = sock.getsockname()[1]
    return port


async def test_turned_off_there_is_no_limiter(app: FastAPI, client: httpx2.AsyncClient) -> None:
    assert app.state.rate_limiter is None


@pytest.fixture
async def redis_down_client() -> AsyncIterator[httpx2.AsyncClient]:
    """The app with rate limiting on (1 request a minute) and Redis unreachable."""
    settings = Settings(
        _env_file=None,
        env="test",
        rate_limit=RateLimitSettings(enabled=True, default_rpm=1),
        redis=RedisSettings(
            dsn=SecretStr(f"redis://127.0.0.1:{closed_port()}/0"), connect_timeout_s=0.1
        ),
    )
    app = skip_auth(create_app(settings))
    app.dependency_overrides[get_providers] = lambda: {"mock": FakeProvider()}
    transport = httpx2.ASGITransport(app=app)
    async with (
        app.router.lifespan_context(app),
        httpx2.AsyncClient(transport=transport, base_url="http://testserver") as client,
    ):
        yield client


async def test_with_redis_down_requests_are_let_through_and_logged(
    redis_down_client: httpx2.AsyncClient, caplog: pytest.LogCaptureFixture
) -> None:
    """Fail open: a Redis outage must not refuse every request."""
    with caplog.at_level(logging.WARNING, logger="gateway.limits"):
        responses = [
            await redis_down_client.post("/v1/chat/completions", json=CHAT) for _ in range(3)
        ]

    # With Redis up, an rpm of 1 would have refused the second and third.
    assert [response.status_code for response in responses] == [200, 200, 200]
    # Twice a request: its requests-per-minute check and its tokens-per-minute reservation.
    assert caplog.text.count("rate_limit_unavailable") == 6
    # Refused on Linux, a connect timeout on Windows: either way, named by type.
    assert "ConnectionError" in caplog.text or "TimeoutError" in caplog.text
    # Nothing was checked, so nothing is claimed about the key's limits.
    assert not any(name.startswith("x-ratelimit") for name in responses[0].headers)
