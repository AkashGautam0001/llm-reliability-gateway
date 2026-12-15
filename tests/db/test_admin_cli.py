"""The admin CLI end to end: real commands, a real PostgreSQL, and the audit trail.

Sync tests: the CLI runs its own event loop (``asyncio.run``), as it does in a shell.
"""

import asyncio
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from sqlalchemy import text
from typer.testing import CliRunner

from gateway import cli
from gateway.admin import service
from gateway.auth.authenticator import REVOKED, Authenticator
from gateway.auth.keys import ApiKeyParts, hash_api_key, parse_api_key
from gateway.auth.principal import Scopes
from gateway.auth.store import SqlKeyStore
from gateway.core.errors import AuthenticationError
from gateway.db import Base, create_session_factory
from gateway.settings import get_settings
from tests.db.conftest import engine_for

runner = CliRunner()


@pytest.fixture(autouse=True)
def database(migrated_dsn: str, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    """Point the CLI at the migrated test database, emptied before each test."""
    monkeypatch.setenv("GATEWAY_DATABASE__DSN", migrated_dsn)
    monkeypatch.setenv("GATEWAY_ENV", "test")
    tables = ", ".join(table.name for table in Base.metadata.sorted_tables)
    sql(migrated_dsn, f"TRUNCATE {tables} CASCADE")
    yield migrated_dsn


def sql(dsn: str, statement: str, **params: Any) -> list[tuple[Any, ...]]:
    async def run() -> list[tuple[Any, ...]]:
        engine = engine_for(dsn)
        try:
            async with engine.begin() as conn:
                result = await conn.execute(text(statement), params)
                return [tuple(row) for row in result] if result.returns_rows else []
        finally:
            await engine.dispose()

    return asyncio.run(run())


def gateway(*args: str) -> tuple[int, str, str]:
    result = runner.invoke(cli.app, [*args, "--actor", "cli:tester"])
    return result.exit_code, result.stdout, result.stderr


def audit(dsn: str) -> list[tuple[Any, ...]]:
    return sql(
        dsn, "SELECT action, actor, tenant_id, target_id, details FROM audit_log ORDER BY at"
    )


def create_key(*extra: str, tenant: str = "acme") -> str:
    code, out, err = gateway("keys", "create", "--tenant", tenant, "--name", "ci", *extra)
    assert code == 0, err
    return out.strip()


@pytest.fixture
def acme() -> uuid.UUID:
    code, out, err = gateway("tenants", "create", "acme")
    assert code == 0, err
    return uuid.UUID(out.strip())


def authenticate(dsn: str, plain: str) -> Any:
    async def run() -> Any:
        engine = engine_for(dsn)
        try:
            settings = get_settings()
            store = SqlKeyStore(create_session_factory(engine))
            auth = Authenticator(store, settings.auth, env=settings.env)
            try:
                return await auth.authenticate(plain)
            finally:
                await auth.aclose()
        finally:
            await engine.dispose()

    return asyncio.run(run())


# --- tenants ----------------------------------------------------------------------------------


def test_create_a_tenant(database: str) -> None:
    code, out, err = gateway("tenants", "create", "acme")

    assert code == 0
    tenant_id = uuid.UUID(out.strip())  # stdout is just the id, for scripts
    assert "Created tenant 'acme'" in err
    assert sql(database, "SELECT id, name FROM tenants") == [(tenant_id, "acme")]
    assert audit(database) == [
        ("tenant.create", "cli:tester", tenant_id, tenant_id, {"name": "acme"})
    ]


def test_a_duplicate_tenant_is_refused_and_not_audited(database: str, acme: uuid.UUID) -> None:
    code, out, err = gateway("tenants", "create", "acme")

    assert code == 1
    assert out == ""
    assert "already exists" in err
    assert len(audit(database)) == 1


# --- keys create ------------------------------------------------------------------------------


def test_create_a_key_prints_it_once_and_stores_only_its_hash(
    database: str, acme: uuid.UUID
) -> None:
    code, out, err = gateway(
        "keys", "create", "--tenant", "acme", "--name", "ci", "--alias", "fast", "--alias", "smart"
    )

    assert code == 0
    plain = out.strip()
    key = parse_api_key(plain)  # stdout is exactly the key
    assert key.env == "test"
    assert "shown only this once" in err
    assert key.secret not in err  # the message names the key by prefix only

    [(prefix, stored_hash, aliases, admin, expires)] = sql(
        database, "SELECT prefix, key_hash, aliases, is_admin, expires_at FROM api_keys"
    )
    assert prefix == key.prefix
    assert stored_hash == hash_api_key(key, get_settings().auth.key_pepper)
    assert (sorted(aliases), admin, expires) == (["fast", "smart"], False, None)


def test_the_plain_key_is_stored_nowhere(database: str, acme: uuid.UUID) -> None:
    plain = create_key("--all-aliases")
    secret = parse_api_key(plain).secret

    dump = str(sql(database, "SELECT * FROM api_keys")) + str(
        sql(database, "SELECT * FROM audit_log")
    )

    assert plain not in dump
    assert secret not in dump


def test_the_issued_key_authenticates_with_its_scopes(database: str, acme: uuid.UUID) -> None:
    plain = create_key("--alias", "fast", "--admin")

    principal = authenticate(database, plain)

    assert principal.tenant_id == acme
    assert principal.tenant_name == "acme"
    assert principal.scopes == Scopes(aliases=frozenset({"fast"}), admin=True)


def test_a_key_can_have_its_own_rate_limit(database: str, acme: uuid.UUID) -> None:
    plain = create_key("--all-aliases", "--rpm", "120")

    assert authenticate(database, plain).rpm_limit == 120
    [(_, _, _, _, details)] = audit(database)[1:]
    assert details["rpm_limit"] == 120
    out = runner.invoke(cli.app, ["keys", "list"]).stdout
    assert out.splitlines()[1].split()[6] == "120"


def test_without_rpm_a_key_uses_the_gateway_default(database: str, acme: uuid.UUID) -> None:
    plain = create_key("--all-aliases")

    assert authenticate(database, plain).rpm_limit is None
    assert sql(database, "SELECT rpm_limit FROM api_keys") == [(None,)]


def test_rpm_must_be_positive(database: str, acme: uuid.UUID) -> None:
    code, _, err = gateway("keys", "create", "--tenant", "acme", "--name", "ci", "--rpm", "0")

    assert code != 0
    assert "--rpm" in err


def test_the_database_refuses_a_nonpositive_rpm(database: str, acme: uuid.UUID) -> None:
    with pytest.raises(Exception, match="ck_api_keys_rpm_limit_positive"):
        sql(
            database,
            "INSERT INTO api_keys (id, tenant_id, name, prefix, key_hash, rpm_limit) "
            "VALUES (:id, :tenant, 'k', 'p', :hash, 0)",
            id=uuid.uuid4(),
            tenant=acme,
            hash=bytes(32),
        )


def test_create_is_audited(database: str, acme: uuid.UUID) -> None:
    plain = create_key("--all-aliases", "--expires-in-days", "30")

    [_, (action, actor, tenant_id, target_id, details)] = audit(database)
    [(key_id, expires_at)] = sql(database, "SELECT id, expires_at FROM api_keys")
    assert (action, actor, tenant_id, target_id) == ("key.create", "cli:tester", acme, key_id)
    assert details == {
        "prefix": parse_api_key(plain).prefix,
        "name": "ci",
        "aliases": ["*"],
        "admin": False,
        "expires_at": expires_at.isoformat(),
        "rpm_limit": None,
    }
    assert timedelta(days=29, hours=23) < expires_at - datetime.now(UTC) <= timedelta(days=30)


def test_a_key_for_an_unknown_tenant_is_refused(database: str) -> None:
    code, out, err = gateway("keys", "create", "--tenant", "nobody", "--name", "ci", "--admin")

    assert (code, out) == (1, "")
    assert "no tenant named 'nobody'" in err
    assert sql(database, "SELECT count(*) FROM api_keys") == [(0,)]
    assert audit(database) == []


def test_a_prefix_collision_draws_again(
    database: str, acme: uuid.UUID, monkeypatch: pytest.MonkeyPatch
) -> None:
    existing = parse_api_key(create_key("--admin"))
    fresh = ApiKeyParts(env="test", prefix="f" * 12, secret="S" * 43)
    draws = iter([ApiKeyParts("test", existing.prefix, "R" * 43), fresh])
    monkeypatch.setattr(service, "generate_api_key", lambda env: next(draws))

    assert create_key("--admin") == fresh.plaintext()
    assert sql(database, "SELECT count(*) FROM api_keys") == [(2,)]


def test_endless_prefix_collisions_give_up(
    database: str, acme: uuid.UUID, monkeypatch: pytest.MonkeyPatch
) -> None:
    existing = parse_api_key(create_key("--admin"))
    monkeypatch.setattr(
        service, "generate_api_key", lambda env: ApiKeyParts("test", existing.prefix, "R" * 43)
    )

    code, _, err = gateway("keys", "create", "--tenant", "acme", "--name", "x", "--admin")

    assert code == 1
    assert "could not draw an unused key prefix" in err
    assert len(audit(database)) == 2  # the tenant and the first key, nothing more


# --- keys revoke ------------------------------------------------------------------------------


def test_revoke_a_key(database: str, acme: uuid.UUID) -> None:
    plain = create_key("--all-aliases")
    prefix = parse_api_key(plain).prefix

    code, _, err = gateway("keys", "revoke", prefix)

    assert code == 0
    assert f"Revoked key {prefix}" in err
    [(revoked_at,)] = sql(database, "SELECT revoked_at FROM api_keys")
    assert revoked_at is not None
    action, actor, tenant_id, _, details = audit(database)[-1]
    assert (action, actor, tenant_id, details) == (
        "key.revoke",
        "cli:tester",
        acme,
        {"prefix": prefix},
    )
    with pytest.raises(AuthenticationError, match=REVOKED):
        authenticate(database, plain)


def test_revoking_twice_is_refused(database: str, acme: uuid.UUID) -> None:
    prefix = parse_api_key(create_key("--admin")).prefix
    gateway("keys", "revoke", prefix)

    code, _, err = gateway("keys", "revoke", prefix)

    assert code == 1
    assert "already revoked" in err
    assert [row[0] for row in audit(database)].count("key.revoke") == 1


def test_revoking_an_unknown_prefix_is_refused(database: str) -> None:
    code, _, err = gateway("keys", "revoke", "0123456789ab")

    assert code == 1
    assert "no key with prefix" in err


# --- keys list --------------------------------------------------------------------------------


def test_list_shows_metadata_and_never_a_secret(database: str, acme: uuid.UUID) -> None:
    active = parse_api_key(create_key("--alias", "fast"))
    revoked = parse_api_key(create_key("--all-aliases", "--admin"))
    gateway("keys", "revoke", revoked.prefix)

    result = runner.invoke(cli.app, ["keys", "list"])

    assert result.exit_code == 0
    header, *rows = result.stdout.splitlines()
    assert header.split() == [
        "PREFIX", "TENANT", "NAME", "STATUS", "ALIASES", "ADMIN", "RPM", "EXPIRES", "LAST", "USED"
    ]  # fmt: skip
    by_prefix = {row.split()[0]: row.split() for row in rows}
    assert by_prefix[active.prefix][1:7] == ["acme", "ci", "active", "fast", "no", "default"]
    assert by_prefix[revoked.prefix][1:7] == ["acme", "ci", "revoked", "*", "yes", "default"]
    for key in (active, revoked):
        assert key.secret not in result.stdout


def test_list_filters_by_tenant(database: str, acme: uuid.UUID) -> None:
    gateway("tenants", "create", "globex")
    mine = parse_api_key(create_key("--admin")).prefix
    theirs = parse_api_key(create_key("--admin", tenant="globex")).prefix

    out = runner.invoke(cli.app, ["keys", "list", "--tenant", "acme"]).stdout

    assert mine in out
    assert theirs not in out


def test_list_with_no_keys(database: str) -> None:
    result = runner.invoke(cli.app, ["keys", "list"])

    assert (result.exit_code, result.stdout) == (0, "")
    assert "No keys." in result.stderr


def test_list_for_an_unknown_tenant_is_an_error(database: str) -> None:
    result = runner.invoke(cli.app, ["keys", "list", "--tenant", "nobody"])

    assert result.exit_code == 1
    assert "no tenant named 'nobody'" in result.stderr


def test_list_shows_expired_keys_as_expired(database: str, acme: uuid.UUID) -> None:
    prefix = parse_api_key(create_key("--admin")).prefix
    sql(database, "UPDATE api_keys SET expires_at = now() - interval '1 minute'")

    out = runner.invoke(cli.app, ["keys", "list"]).stdout

    assert (
        next(line for line in out.splitlines() if line.startswith(prefix)).split()[3] == "expired"
    )
