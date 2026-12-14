"""Add key scopes: allowed aliases and the admin flag.

Revision ID: 5d8e2b7c1f90
Revises: a3f1c9d2e7b4
Create Date: 2026-12-14 15:00:00.000000+00:00

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "5d8e2b7c1f90"
down_revision: str | Sequence[str] | None = "a3f1c9d2e7b4"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # Keys issued before scopes existed could call every alias. They keep that ("*"),
    # so this deploy breaks no client; only keys created from now on start with none.
    op.add_column(
        "api_keys",
        sa.Column(
            "aliases",
            postgresql.ARRAY(sa.String(length=64)),
            server_default=sa.text("'{*}'"),
            nullable=False,
        ),
    )
    op.alter_column("api_keys", "aliases", server_default=sa.text("'{}'"))
    op.add_column(
        "api_keys",
        sa.Column("is_admin", sa.Boolean(), server_default=sa.text("false"), nullable=False),
    )


def downgrade() -> None:
    op.drop_column("api_keys", "is_admin")
    op.drop_column("api_keys", "aliases")
