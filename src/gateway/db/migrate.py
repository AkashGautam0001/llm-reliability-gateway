"""Apply database migrations.

``python -m gateway.db.migrate`` upgrades to the latest revision. It runs as its own
step (the ``migrate`` service in compose) before the gateway starts, never inside the
app: with several gateway replicas, each would race to migrate the same database.

For writing migrations, use the ``alembic`` CLI from the repo root (``alembic.ini``),
e.g. ``uv run alembic revision --autogenerate -m "add budgets"``.
"""

import argparse
from collections.abc import Sequence

from alembic import command
from alembic.config import Config

from gateway.core.logging import configure_logging
from gateway.settings import get_settings

# A package resource, not a file path: found the same way in the repo and in the
# installed wheel inside the image.
SCRIPT_LOCATION = "gateway.db:migrations"


def alembic_config(dsn: str | None = None) -> Config:
    """An Alembic config with no ini file. ``dsn`` overrides the one from the settings."""
    config = Config()
    config.set_main_option("script_location", SCRIPT_LOCATION)
    if dsn is not None:
        config.attributes["dsn"] = dsn
    return config


def upgrade(revision: str = "head", *, dsn: str | None = None) -> None:
    command.upgrade(alembic_config(dsn), revision)


def downgrade(revision: str, *, dsn: str | None = None) -> None:
    command.downgrade(alembic_config(dsn), revision)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Upgrade the gateway's database schema.")
    parser.add_argument("revision", nargs="?", default="head", help="target (default: head)")
    args = parser.parse_args(argv)
    configure_logging(get_settings().log)
    upgrade(args.revision)


if __name__ == "__main__":
    main()
