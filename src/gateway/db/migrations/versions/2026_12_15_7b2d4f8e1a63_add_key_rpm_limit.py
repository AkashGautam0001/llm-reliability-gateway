"""Add a per-key requests-per-minute limit.

Revision ID: 7b2d4f8e1a63
Revises: c4e9a1f3b6d2
Create Date: 2026-12-15 09:00:00.000000+00:00

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "7b2d4f8e1a63"
down_revision: str | Sequence[str] | None = "c4e9a1f3b6d2"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # Nullable, no default: existing keys get NULL, which means "the configured
    # default", so this deploy changes no key's limit.
    op.add_column("api_keys", sa.Column("rpm_limit", sa.Integer(), nullable=True))
    # op.f: the name is final, as the models' naming convention spells it.
    op.create_check_constraint(op.f("ck_api_keys_rpm_limit_positive"), "api_keys", "rpm_limit > 0")


def downgrade() -> None:
    op.drop_constraint(op.f("ck_api_keys_rpm_limit_positive"), "api_keys", type_="check")
    op.drop_column("api_keys", "rpm_limit")
