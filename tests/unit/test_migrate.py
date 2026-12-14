"""The migration tooling without a database: the revision graph and offline SQL."""

import pytest
from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory

from gateway.db import migrate

DSN = "postgresql+asyncpg://gw:pg-planted@db:5432/gw"


def script() -> ScriptDirectory:
    return ScriptDirectory.from_config(migrate.alembic_config())


def test_there_is_exactly_one_head() -> None:
    """Two heads means two branches of migrations that were never merged."""
    assert len(script().get_heads()) == 1


def test_every_revision_has_a_message_and_a_downgrade() -> None:
    for revision in script().walk_revisions():
        assert revision.doc, f"{revision.revision} has no message"
        assert hasattr(revision.module, "downgrade")


def test_config_keeps_the_dsn_out_of_the_ini_options() -> None:
    config = migrate.alembic_config(DSN)

    assert config.get_main_option("script_location") == "gateway.db:migrations"
    assert config.attributes["dsn"] == DSN
    assert config.get_main_option("sqlalchemy.url") is None


def test_offline_upgrade_prints_the_schema(capsys: pytest.CaptureFixture[str]) -> None:
    command.upgrade(migrate.alembic_config(DSN), "head", sql=True)

    sql = capsys.readouterr().out
    assert "CREATE TABLE tenants" in sql
    assert "CREATE TABLE api_keys" in sql
    assert "ON DELETE CASCADE" in sql
    assert "pg-planted" not in sql


def test_offline_downgrade_drops_in_reverse_order(capsys: pytest.CaptureFixture[str]) -> None:
    command.downgrade(migrate.alembic_config(DSN), "head:base", sql=True)

    sql = capsys.readouterr().out
    assert sql.index("DROP TABLE api_keys") < sql.index("DROP TABLE tenants")


@pytest.mark.parametrize(("argv", "revision"), [([], "head"), (["a3f1c9d2e7b4"], "a3f1c9d2e7b4")])
def test_main_upgrades_to_the_requested_revision(
    monkeypatch: pytest.MonkeyPatch, argv: list[str], revision: str
) -> None:
    calls: list[tuple[Config, str]] = []
    monkeypatch.setattr(command, "upgrade", lambda c, r: calls.append((c, r)))

    migrate.main(argv)

    [(config, target)] = calls
    assert target == revision
    assert "dsn" not in config.attributes  # the settings decide
