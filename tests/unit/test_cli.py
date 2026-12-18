"""The admin CLI without a database: help, argument checks, and refusals that happen
before any query (the engine is lazy, so none of these needs PostgreSQL)."""

import getpass

import pytest
from typer.testing import CliRunner

from gateway import cli

runner = CliRunner()


def invoke(*args: str) -> tuple[int, str, str]:
    result = runner.invoke(cli.app, list(args))
    return result.exit_code, result.stdout, result.stderr


def test_help_lists_the_command_groups() -> None:
    code, out, _ = invoke("--help")

    assert code == 0
    assert "tenants" in out
    assert "keys" in out
    assert "budgets" in out
    assert "worker" in out


@pytest.mark.parametrize("group", ["keys", "tenants", "budgets", "worker"])
def test_a_group_without_a_command_shows_its_help(group: str) -> None:
    code, out, err = invoke(group)

    assert "Usage" in out + err
    assert code in (0, 2)  # click's "no args is help" exit code varies by version


def test_create_refuses_both_alias_forms() -> None:
    code, out, err = invoke(
        "keys", "create", "--tenant", "acme", "--name", "ci", "--alias", "fast", "--all-aliases"
    )

    assert code == 1
    assert out == ""
    assert "either --alias or --all-aliases" in err


def test_create_refuses_a_key_allowed_nothing() -> None:
    code, out, err = invoke("keys", "create", "--tenant", "acme", "--name", "ci")

    assert code == 1
    assert out == ""
    assert "would be allowed nothing" in err


@pytest.mark.parametrize("alias", ["*", "", "has space", "a" * 65])
def test_create_refuses_a_bad_alias(alias: str) -> None:
    code, _, err = invoke("keys", "create", "--tenant", "acme", "--name", "ci", "--alias", alias)

    assert code == 1
    assert "invalid alias" in err


@pytest.mark.parametrize("name", ["", "   ", "x" * 101])
def test_create_refuses_a_bad_key_name(name: str) -> None:
    code, _, err = invoke("keys", "create", "--tenant", "acme", "--name", name, "--admin")

    assert code == 1
    assert "key name must be 1 to 100 characters" in err


def test_create_refuses_a_non_positive_expiry() -> None:
    code, _, _ = invoke(
        "keys", "create", "--tenant", "a", "--name", "ci", "--admin", "--expires-in-days", "0"
    )

    assert code == 2  # rejected by the option's own validation


@pytest.mark.parametrize("prefix", ["", "abc", "GW_TEST", "0123456789AB", "gw_test_0123456789ab"])
def test_revoke_refuses_something_that_is_not_a_prefix(prefix: str) -> None:
    code, _, err = invoke("keys", "revoke", prefix)

    assert code == 1
    assert "is not a key prefix" in err


def test_tenant_create_refuses_a_bad_name() -> None:
    code, _, err = invoke("tenants", "create", " ")

    assert code == 1
    assert "tenant name must be 1 to 100 characters" in err


def test_an_unreachable_database_is_a_clear_error_without_the_dsn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GATEWAY_DATABASE__DSN", "postgresql+asyncpg://gw:pg-planted@127.0.0.1:1/gw")

    code, out, err = invoke("keys", "list")

    assert code == 1
    assert out == ""
    assert "cannot reach the database" in err
    assert "pg-planted" not in err


def test_the_actor_defaults_to_the_os_user(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(getpass, "getuser", lambda: "alice")

    assert cli.default_actor() == "cli:alice"


def test_the_actor_falls_back_when_there_is_no_user_name(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_user() -> str:
        raise OSError("no user name for uid 10001")

    monkeypatch.setattr(getpass, "getuser", no_user)

    assert cli.default_actor() == "cli:unknown"


def test_main_runs_the_app(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.argv", ["gateway", "--help"])

    with pytest.raises(SystemExit) as exc_info:
        cli.main()

    assert exc_info.value.code == 0


def test_worker_usage_runs_the_usage_writer_with_the_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ran: list[object] = []

    async def fake_run(settings: object) -> None:
        ran.append(settings)

    monkeypatch.setattr(cli, "run_usage_worker", fake_run)

    code, _, _ = invoke("worker", "usage")

    assert code == 0
    assert ran == [cli.get_settings()]
