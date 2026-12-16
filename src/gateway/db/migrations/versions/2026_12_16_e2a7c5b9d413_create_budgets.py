"""Create budgets, with the budget_scope and budget_period enum types.

Revision ID: e2a7c5b9d413
Revises: 7b2d4f8e1a63
Create Date: 2026-12-16 10:00:00.000000+00:00

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "e2a7c5b9d413"
down_revision: str | Sequence[str] | None = "7b2d4f8e1a63"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# create_type=False: created and dropped explicitly below, so that a downgrade removes
# them too (dropping the table leaves a PostgreSQL enum type behind).
budget_scope = postgresql.ENUM("tenant", "key", name="budget_scope", create_type=False)
budget_period = postgresql.ENUM("daily", "monthly", name="budget_period", create_type=False)


def upgrade() -> None:
    bind = op.get_bind()
    budget_scope.create(bind)
    budget_period.create(bind)
    op.create_table(
        "budgets",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("tenant_id", sa.Uuid(), nullable=False),
        sa.Column("key_id", sa.Uuid(), nullable=True),
        sa.Column("scope", budget_scope, nullable=False),
        sa.Column("period", budget_period, nullable=False),
        sa.Column("limit_usd", sa.Numeric(precision=18, scale=9), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint("limit_usd > 0", name=op.f("ck_budgets_limit_usd_positive")),
        sa.CheckConstraint(
            "(scope = 'key') = (key_id IS NOT NULL)", name=op.f("ck_budgets_key_id_matches_scope")
        ),
        sa.ForeignKeyConstraint(
            ["key_id"],
            ["api_keys.id"],
            name=op.f("fk_budgets_key_id_api_keys"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["tenant_id"],
            ["tenants.id"],
            name=op.f("fk_budgets_tenant_id_tenants"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_budgets")),
    )
    op.create_index(op.f("ix_budgets_tenant_id"), "budgets", ["tenant_id"], unique=False)
    # One budget per scope and period; partial, because NULL key_ids never compare equal.
    op.create_index(
        "uq_budgets_tenant_period",
        "budgets",
        ["tenant_id", "period"],
        unique=True,
        postgresql_where=sa.text("key_id IS NULL"),
    )
    op.create_index(
        "uq_budgets_key_period",
        "budgets",
        ["key_id", "period"],
        unique=True,
        postgresql_where=sa.text("key_id IS NOT NULL"),
    )


def downgrade() -> None:
    op.drop_index("uq_budgets_key_period", table_name="budgets")
    op.drop_index("uq_budgets_tenant_period", table_name="budgets")
    op.drop_index(op.f("ix_budgets_tenant_id"), table_name="budgets")
    op.drop_table("budgets")
    bind = op.get_bind()
    budget_period.drop(bind)
    budget_scope.drop(bind)
