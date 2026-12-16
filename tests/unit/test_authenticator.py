"""The Authenticator against an in-memory key store: every way in, and every way out."""

import asyncio
import logging
import uuid
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest
from pydantic import SecretStr

from gateway.auth.authenticator import EXPIRED, INVALID, MISSING, REVOKED, Authenticator
from gateway.auth.principal import Scopes
from gateway.core.budgets import Budget, BudgetPeriod, BudgetScope
from gateway.core.errors import AuthenticationError
from gateway.settings import AuthSettings
from tests.fakes import FakeClock, FakeKeyStore

PEPPER = SecretStr("unit-test-pepper-" + "x" * 32)
NOW = datetime(2026, 12, 14, 12, 0, tzinfo=UTC)


class Wall:
    """The wall clock the authenticator checks expiry against."""

    def __init__(self) -> None:
        self.now = NOW

    def __call__(self) -> datetime:
        return self.now


@pytest.fixture
def store() -> FakeKeyStore:
    return FakeKeyStore()


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def wall() -> Wall:
    return Wall()


@pytest.fixture
def settings() -> AuthSettings:
    return AuthSettings(key_pepper=PEPPER, cache_ttl_s=30, last_used_interval_s=60)


@pytest.fixture
def auth(
    store: FakeKeyStore, settings: AuthSettings, clock: FakeClock, wall: Wall
) -> Authenticator:
    return Authenticator(store, settings, env="test", clock=clock, now=wall)


async def refused(auth: Authenticator, presented: str | None) -> str:
    with pytest.raises(AuthenticationError) as exc_info:
        await auth.authenticate(presented)
    return exc_info.value.message


# --- the way in -------------------------------------------------------------------------------


async def test_a_valid_key_yields_its_principal(auth: Authenticator, store: FakeKeyStore) -> None:
    plain, row = store.issue(PEPPER, tenant_name="acme")

    principal = await auth.authenticate(plain)

    assert principal.tenant_id == row.tenant_id
    assert principal.tenant_name == "acme"
    assert principal.key_id == row.key_id
    assert principal.key_prefix == row.prefix


async def test_a_key_not_yet_expired_works(auth: Authenticator, store: FakeKeyStore) -> None:
    plain, _ = store.issue(PEPPER, expires_at=NOW + timedelta(seconds=1))

    assert await auth.authenticate(plain)


async def test_a_revocation_scheduled_for_later_has_not_happened_yet(
    auth: Authenticator, store: FakeKeyStore
) -> None:
    plain, _ = store.issue(PEPPER, revoked_at=NOW + timedelta(hours=1))

    assert await auth.authenticate(plain)


# --- the ways out -----------------------------------------------------------------------------


@pytest.mark.parametrize("presented", [None, ""])
async def test_a_missing_key_is_refused(auth: Authenticator, presented: str | None) -> None:
    assert await refused(auth, presented) == MISSING


@pytest.mark.parametrize("presented", ["sk-not-ours", "gw_test_nothex", "x" * 10_000])
async def test_a_malformed_key_is_refused_without_a_lookup(
    auth: Authenticator, store: FakeKeyStore, presented: str
) -> None:
    assert await refused(auth, presented) == INVALID
    assert store.finds == 0


async def test_a_key_for_another_environment_is_refused_without_a_lookup(
    auth: Authenticator, store: FakeKeyStore
) -> None:
    plain, _ = store.issue(PEPPER, env="prod")

    assert await refused(auth, plain) == INVALID
    assert store.finds == 0


async def test_an_unknown_key_is_refused(auth: Authenticator, store: FakeKeyStore) -> None:
    plain, row = store.issue(PEPPER)
    del store.rows[row.prefix]

    assert await refused(auth, plain) == INVALID


async def test_a_wrong_secret_is_refused(auth: Authenticator, store: FakeKeyStore) -> None:
    plain, _ = store.issue(PEPPER)
    wrong = plain[:-1] + ("a" if plain[-1] != "a" else "b")

    assert await refused(auth, wrong) == INVALID


async def test_a_key_hashed_with_another_pepper_is_refused(
    auth: Authenticator, store: FakeKeyStore
) -> None:
    plain, _ = store.issue(SecretStr("some-other-pepper-" + "y" * 32))

    assert await refused(auth, plain) == INVALID


async def test_a_revoked_key_is_refused(auth: Authenticator, store: FakeKeyStore) -> None:
    plain, _ = store.issue(PEPPER, revoked_at=NOW - timedelta(seconds=1))

    assert await refused(auth, plain) == REVOKED


async def test_an_expired_key_is_refused(auth: Authenticator, store: FakeKeyStore) -> None:
    plain, _ = store.issue(PEPPER, expires_at=NOW)

    assert await refused(auth, plain) == EXPIRED


async def test_revoked_or_expired_is_only_told_to_the_key_holder(
    auth: Authenticator, store: FakeKeyStore
) -> None:
    """Someone guessing at a revoked key's prefix learns nothing about it."""
    plain, _ = store.issue(PEPPER, revoked_at=NOW - timedelta(days=1))
    guess = plain[:-1] + ("a" if plain[-1] != "a" else "b")

    assert await refused(auth, guess) == INVALID


# --- the cache --------------------------------------------------------------------------------


async def test_a_cache_hit_skips_the_store(auth: Authenticator, store: FakeKeyStore) -> None:
    plain, _ = store.issue(PEPPER)

    for _ in range(5):
        await auth.authenticate(plain)

    assert store.finds == 1


async def test_a_cache_hit_still_checks_the_secret(
    auth: Authenticator, store: FakeKeyStore
) -> None:
    plain, _ = store.issue(PEPPER)
    await auth.authenticate(plain)
    wrong = plain[:-1] + ("a" if plain[-1] != "a" else "b")

    assert await refused(auth, wrong) == INVALID
    assert store.finds == 1  # refused from the cached row


async def test_a_cached_key_still_expires_on_time(
    auth: Authenticator, store: FakeKeyStore, wall: Wall
) -> None:
    plain, _ = store.issue(PEPPER, expires_at=NOW + timedelta(seconds=10))
    await auth.authenticate(plain)

    wall.now += timedelta(seconds=10)

    assert await refused(auth, plain) == EXPIRED
    assert store.finds == 1


async def test_a_revocation_shows_once_the_cache_entry_expires(
    auth: Authenticator, store: FakeKeyStore, clock: FakeClock
) -> None:
    plain, row = store.issue(PEPPER)
    await auth.authenticate(plain)
    store.rows[row.prefix] = replace(row, revoked_at=NOW - timedelta(seconds=1))

    clock.advance(29)
    assert await auth.authenticate(plain)  # still cached: the documented lag
    clock.advance(1)
    assert await refused(auth, plain) == REVOKED
    assert store.finds == 2


async def test_unknown_keys_are_not_cached(auth: Authenticator, store: FakeKeyStore) -> None:
    plain, row = store.issue(PEPPER)
    del store.rows[row.prefix]
    await refused(auth, plain)

    store.rows[row.prefix] = row  # e.g. a key created just after a failed attempt

    assert await auth.authenticate(plain)


async def test_the_cache_is_bounded(store: FakeKeyStore, clock: FakeClock, wall: Wall) -> None:
    settings = AuthSettings(key_pepper=PEPPER, cache_max_keys=2)
    auth = Authenticator(store, settings, env="test", clock=clock, now=wall)
    keys = [store.issue(PEPPER)[0] for _ in range(3)]

    for plain in keys:
        await auth.authenticate(plain)
    await auth.authenticate(keys[0])  # evicted by the third

    assert store.finds == 4


# --- last_used_at, off the hot path -----------------------------------------------------------


async def test_use_is_recorded_in_the_background(auth: Authenticator, store: FakeKeyStore) -> None:
    plain, row = store.issue(PEPPER)
    store.touch_gate = asyncio.Event()

    await auth.authenticate(plain)  # returns while the write is still waiting

    assert auth.pending_writes == 1
    assert store.touches == []
    store.touch_gate.set()
    await auth.aclose()
    assert store.touches == [(row.key_id, NOW)]
    assert auth.pending_writes == 0


async def test_use_is_recorded_at_most_once_per_interval(
    auth: Authenticator, store: FakeKeyStore, clock: FakeClock, wall: Wall
) -> None:
    plain, row = store.issue(PEPPER)

    for _ in range(10):
        await auth.authenticate(plain)
    clock.advance(59)
    await auth.authenticate(plain)
    await auth.aclose()
    assert len(store.touches) == 1

    clock.advance(1)
    wall.now += timedelta(seconds=60)
    await auth.authenticate(plain)
    await auth.aclose()
    assert store.touches[-1] == (row.key_id, NOW + timedelta(seconds=60))
    assert len(store.touches) == 2


async def test_refused_requests_record_no_use(auth: Authenticator, store: FakeKeyStore) -> None:
    plain, _ = store.issue(PEPPER, revoked_at=NOW - timedelta(seconds=1))

    await refused(auth, plain)
    await auth.aclose()

    assert store.touches == []


async def test_a_failed_write_is_logged_and_never_fails_the_request(
    auth: Authenticator, store: FakeKeyStore, caplog: pytest.LogCaptureFixture
) -> None:
    plain, _ = store.issue(PEPPER)
    store.touch_error = ConnectionError("database went away")

    with caplog.at_level(logging.WARNING, logger="gateway.auth"):
        assert await auth.authenticate(plain)
        await auth.aclose()
        await asyncio.sleep(0)  # let the done-callback run

    assert "last_used_at update failed" in caplog.text
    assert "database went away" in caplog.text
    assert auth.pending_writes == 0


async def test_aclose_with_nothing_pending_returns_at_once(auth: Authenticator) -> None:
    await asyncio.wait_for(auth.aclose(), timeout=1)


async def test_the_principal_carries_the_key_scopes(
    auth: Authenticator, store: FakeKeyStore
) -> None:
    plain, _ = store.issue(PEPPER, aliases=frozenset({"fast"}), is_admin=True)

    principal = await auth.authenticate(plain)

    assert principal.scopes == Scopes(aliases=frozenset({"fast"}), admin=True)


async def test_the_principal_carries_the_key_rate_limit(
    auth: Authenticator, store: FakeKeyStore
) -> None:
    limited, _ = store.issue(PEPPER, rpm_limit=30)
    default, _ = store.issue(PEPPER)

    assert (await auth.authenticate(limited)).rpm_limit == 30
    assert (await auth.authenticate(default)).rpm_limit is None


async def test_the_principal_carries_the_key_budgets(
    auth: Authenticator, store: FakeKeyStore
) -> None:
    budgets = (Budget(BudgetScope.TENANT, uuid.uuid4(), BudgetPeriod.DAILY, Decimal("5")),)
    capped, _ = store.issue(PEPPER, budgets=budgets)
    unlimited, _ = store.issue(PEPPER)

    assert (await auth.authenticate(capped)).budgets == budgets
    assert (await auth.authenticate(unlimited)).budgets == ()
