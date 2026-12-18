"""Tenants, their API keys, their spending budgets, and the usage they generate.

A tenant is the unit that owns keys, budgets and usage. A key belongs to exactly one
tenant; deleting the tenant deletes its keys and budgets, but not its usage.

No ORM relationships between the two: with async sessions, touching an unloaded
relationship raises instead of quietly running a query, so lookups are explicit joins.
"""

import uuid
from datetime import date, datetime
from decimal import Decimal
from enum import StrEnum

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    Enum,
    ForeignKey,
    Index,
    LargeBinary,
    Numeric,
    PrimaryKeyConstraint,
    SmallInteger,
    String,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.orm import Mapped, mapped_column

from gateway.core.budgets import BudgetPeriod, BudgetScope
from gateway.db.base import Base


class Tenant(Base):
    __tablename__ = "tenants"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(String(100), unique=True)
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())

    def __repr__(self) -> str:
        return f"Tenant(id={self.id!s}, name={self.name!r})"


class ApiKey(Base):
    """One API key. Only its HMAC is stored: the plain key is shown once, at creation.

    ``prefix`` is the public, non-secret part of the key. Authentication looks the row up
    by prefix (unique, so indexed) and then compares hashes in constant time.
    """

    __tablename__ = "api_keys"
    __table_args__ = (CheckConstraint("rpm_limit > 0", name="rpm_limit_positive"),)

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    tenant_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("tenants.id", ondelete="CASCADE"), index=True
    )
    name: Mapped[str] = mapped_column(String(100))
    prefix: Mapped[str] = mapped_column(String(32), unique=True)
    # HMAC-SHA256 digest: 32 raw bytes.
    key_hash: Mapped[bytes] = mapped_column(LargeBinary(32))
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())
    # NULL means "never": no expiry, not revoked, not used yet.
    expires_at: Mapped[datetime | None]
    revoked_at: Mapped[datetime | None]
    last_used_at: Mapped[datetime | None]
    # Scopes. Model aliases this key may use ("*" for all); empty, the default, is none.
    aliases: Mapped[list[str]] = mapped_column(
        ARRAY(String(64)), default=list, server_default=text("'{}'")
    )
    is_admin: Mapped[bool] = mapped_column(default=False, server_default=text("false"))
    # Requests per minute. NULL: the gateway's configured default, so changing that
    # default moves every key that has no limit of its own.
    rpm_limit: Mapped[int | None]

    def __repr__(self) -> str:
        # Never the hash: reprs end up in logs and tracebacks.
        return f"ApiKey(id={self.id!s}, prefix={self.prefix!r}, tenant_id={self.tenant_id!s})"


class AuditLog(Base):
    """One administrative action: who did what, to what, and when. Append-only.

    No foreign keys on purpose: an audit trail must outlive what it describes, so the
    row saying a tenant was created stays after the tenant is deleted.
    """

    __tablename__ = "audit_log"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    at: Mapped[datetime] = mapped_column(server_default=func.now(), index=True)
    actor: Mapped[str] = mapped_column(String(200))  # e.g. "cli:alice"
    action: Mapped[str] = mapped_column(String(64))  # e.g. "key.create"
    tenant_id: Mapped[uuid.UUID | None] = mapped_column(index=True)
    target_id: Mapped[uuid.UUID | None]  # the tenant or key acted on
    # What changed, for a human reading the trail. Never a secret or a key hash.
    details: Mapped[dict[str, object]] = mapped_column(
        JSONB, default=dict, server_default=text("'{}'")
    )

    def __repr__(self) -> str:
        return f"AuditLog(action={self.action!r}, actor={self.actor!r}, target={self.target_id!s})"


def _db_enum[E: StrEnum](enum: type[E], name: str) -> "Enum":
    """A native PostgreSQL enum type storing the members' values ("daily"), not their
    Python names ("DAILY"): the values are what SQL, the CLI and the logs all use."""
    return Enum(enum, name=name, values_callable=lambda members: [m.value for m in members])


class SpendingBudget(Base):
    """A cap on what a tenant, or one of its keys, may spend per UTC day or month.

    ``tenant_id`` is always set, even for a key's budget: a tenant's budgets are then
    one indexed lookup, and deleting the tenant deletes them all. ``key_id`` is set
    exactly when the scope is ``key`` (a check constraint holds the two together).

    At most one budget per scope and period. Two partial unique indexes say so: a plain
    unique constraint on (tenant_id, key_id, period) would let any number of tenant
    budgets through, because NULL key_ids never compare equal.

    ``limit_usd`` is ``NUMERIC(18, 9)``: exact, to the nano-dollar costs are counted in,
    up to a billion dollars.
    """

    __tablename__ = "budgets"
    __table_args__ = (
        CheckConstraint("limit_usd > 0", name="limit_usd_positive"),
        CheckConstraint("(scope = 'key') = (key_id IS NOT NULL)", name="key_id_matches_scope"),
        Index(
            "uq_budgets_tenant_period",
            "tenant_id",
            "period",
            unique=True,
            postgresql_where=text("key_id IS NULL"),
        ),
        Index(
            "uq_budgets_key_period",
            "key_id",
            "period",
            unique=True,
            postgresql_where=text("key_id IS NOT NULL"),
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    tenant_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("tenants.id", ondelete="CASCADE"), index=True
    )
    key_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("api_keys.id", ondelete="CASCADE"))
    scope: Mapped[BudgetScope] = mapped_column(_db_enum(BudgetScope, "budget_scope"))
    period: Mapped[BudgetPeriod] = mapped_column(_db_enum(BudgetPeriod, "budget_period"))
    limit_usd: Mapped[Decimal] = mapped_column(Numeric(18, 9))
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(server_default=func.now(), onupdate=func.now())

    def __repr__(self) -> str:
        return (
            f"SpendingBudget(scope={self.scope.value!r}, period={self.period.value!r}, "
            f"limit_usd={self.limit_usd}, tenant_id={self.tenant_id!s})"
        )


class UsageEvent(Base):
    """One request's usage and outcome: what was called, what it used, what it cost.

    Written off the hot path by the usage worker, at least once, so every row must be
    safe to insert twice. ``id`` makes it so: generated once per request by the gateway,
    it is the key ``INSERT ... ON CONFLICT (id) DO NOTHING`` deduplicates on. Not the
    request id: a client may send its own ``X-Request-Id`` and reuse it across requests
    (a retry often does), and two requests' usage must never collapse into one row.
    ``request_id`` is kept, indexed, to find a request's row from its logs.

    No foreign keys, as with the audit log: usage is a financial record, and outlives a
    revoked key or a deleted tenant. And a row the worker can't insert (its key deleted
    meanwhile) would stall the stream behind it.

    ``created_at`` is when the request arrived, set by the gateway, not when the row was
    written: the worker may run seconds or hours behind.
    """

    __tablename__ = "usage_events"
    __table_args__ = (
        CheckConstraint(
            "input_tokens >= 0 AND output_tokens >= 0 AND cached_input_tokens >= 0",
            name="tokens_non_negative",
        ),
        CheckConstraint("cached_input_tokens <= input_tokens", name="cached_within_input"),
        CheckConstraint("cost_usd >= 0", name="cost_non_negative"),
        # A tenant's usage over time: the usage API and support queries.
        Index("ix_usage_events_tenant_id_created_at", "tenant_id", "created_at"),
        # A day's events across all tenants: what the daily rollup reads.
        Index("ix_usage_events_created_at", "created_at"),
        Index("ix_usage_events_request_id", "request_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True)
    request_id: Mapped[str] = mapped_column(String(128))
    created_at: Mapped[datetime]
    tenant_id: Mapped[uuid.UUID]
    key_id: Mapped[uuid.UUID]
    alias: Mapped[str] = mapped_column(String(64))  # the model the client asked for
    # The provider model that answered (or was last tried); NULL if none was called.
    provider: Mapped[str | None] = mapped_column(String(64))
    model: Mapped[str | None] = mapped_column(String(128))
    stream: Mapped[bool]
    status: Mapped[int] = mapped_column(SmallInteger)  # the HTTP status returned
    error_code: Mapped[str | None] = mapped_column(String(64))  # e.g. "budget_exceeded"
    cache_status: Mapped[str | None] = mapped_column(String(16))  # HIT, MISS... or NULL
    input_tokens: Mapped[int] = mapped_column(default=0, server_default=text("0"))
    output_tokens: Mapped[int] = mapped_column(default=0, server_default=text("0"))
    cached_input_tokens: Mapped[int] = mapped_column(default=0, server_default=text("0"))
    usage_estimated: Mapped[bool] = mapped_column(default=False, server_default=text("false"))
    # NULL: the model had no price. A cache hit or a replay is 0, not NULL.
    cost_usd: Mapped[Decimal | None] = mapped_column(Numeric(18, 9))
    attempts: Mapped[int] = mapped_column(SmallInteger, default=0, server_default=text("0"))
    fallback_used: Mapped[bool] = mapped_column(default=False, server_default=text("false"))
    latency_ms: Mapped[int]
    ttft_ms: Mapped[int | None]  # streams: time to the first chunk

    def __repr__(self) -> str:
        return (
            f"UsageEvent(id={self.id!s}, request_id={self.request_id!r}, "
            f"tenant_id={self.tenant_id!s}, alias={self.alias!r}, status={self.status})"
        )


class UsageDaily(Base):
    """Usage summed per tenant, key, alias and UTC day, so reading usage never scans
    events. The primary key is the rollup's grain, and what its upsert conflicts on.

    Rolled up by alias, the model as the client named it: callers never see the provider
    models behind an alias. Requests that failed count in ``requests`` and ``errors``.
    """

    __tablename__ = "usage_daily"
    __table_args__ = (
        # Key and tenant first: the usage API asks for one key's days, in a range.
        PrimaryKeyConstraint("tenant_id", "key_id", "day", "alias"),
    )

    tenant_id: Mapped[uuid.UUID]
    key_id: Mapped[uuid.UUID]
    day: Mapped[date]
    alias: Mapped[str] = mapped_column(String(64))
    requests: Mapped[int] = mapped_column(BigInteger, default=0, server_default=text("0"))
    errors: Mapped[int] = mapped_column(BigInteger, default=0, server_default=text("0"))
    input_tokens: Mapped[int] = mapped_column(BigInteger, default=0, server_default=text("0"))
    output_tokens: Mapped[int] = mapped_column(BigInteger, default=0, server_default=text("0"))
    cached_input_tokens: Mapped[int] = mapped_column(
        BigInteger, default=0, server_default=text("0")
    )
    cost_usd: Mapped[Decimal] = mapped_column(
        Numeric(18, 9), default=Decimal(0), server_default=text("0")
    )
    updated_at: Mapped[datetime] = mapped_column(server_default=func.now(), onupdate=func.now())

    def __repr__(self) -> str:
        return (
            f"UsageDaily(day={self.day}, key_id={self.key_id!s}, alias={self.alias!r}, "
            f"requests={self.requests}, cost_usd={self.cost_usd})"
        )
