"""Tenants and keys: create, revoke, list. Used by the CLI; no I/O of its own.

Every change is written in the same transaction as its audit entry, so the audit log
can't miss an action, nor record one that was rolled back.
"""

import re
import uuid
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Final

from pydantic import SecretStr
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.auth.keys import ApiKeyParts, generate_api_key, hash_api_key
from gateway.auth.principal import ALL_ALIASES
from gateway.db import ApiKey, AuditLog, Tenant
from gateway.settings import Environment

# A random 48-bit prefix collides almost never; when it does, we draw again.
PREFIX_ATTEMPTS: Final = 3
_ALIAS: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,63}")
_PREFIX: Final = re.compile(r"[0-9a-f]{12}")


class AdminError(Exception):
    """A refused action, with a message meant for the operator."""


@dataclass(frozen=True, slots=True)
class IssuedKey:
    """A new key. ``plaintext`` exists only here, in memory: it is never stored."""

    key: ApiKeyParts = field(repr=False)
    key_id: uuid.UUID
    tenant_name: str
    aliases: frozenset[str]
    admin: bool
    expires_at: datetime | None
    rpm_limit: int | None = None

    @property
    def plaintext(self) -> str:
        return self.key.plaintext()


@dataclass(frozen=True, slots=True)
class KeyInfo:
    """What ``keys list`` shows. Has no field that could hold a secret or a hash."""

    prefix: str
    tenant_name: str
    name: str
    aliases: tuple[str, ...]
    admin: bool
    created_at: datetime
    expires_at: datetime | None
    revoked_at: datetime | None
    last_used_at: datetime | None
    rpm_limit: int | None = None

    def status(self, now: datetime) -> str:
        if self.revoked_at is not None and self.revoked_at <= now:
            return "revoked"
        if self.expires_at is not None and self.expires_at <= now:
            return "expired"
        return "active"


def _name(value: str, what: str) -> str:
    value = value.strip()
    if not 1 <= len(value) <= 100:
        msg = f"{what} must be 1 to 100 characters"
        raise AdminError(msg)
    return value


def _aliases(aliases: Iterable[str], *, all_aliases: bool) -> frozenset[str]:
    if all_aliases:
        return frozenset({ALL_ALIASES})
    result = frozenset(aliases)
    for alias in sorted(result):
        if not _ALIAS.fullmatch(alias):
            msg = f"invalid alias {alias!r} (use --all-aliases for every alias)"
            raise AdminError(msg)
    return result


def _audit(
    session: AsyncSession,
    *,
    actor: str,
    action: str,
    tenant_id: uuid.UUID | None,
    target_id: uuid.UUID | None,
    details: dict[str, object],
) -> None:
    session.add(
        AuditLog(
            actor=actor,
            action=action,
            tenant_id=tenant_id,
            target_id=target_id,
            details=details,
        )
    )


async def _tenant(session: AsyncSession, name: str) -> Tenant:
    tenant = await session.scalar(select(Tenant).where(Tenant.name == name))
    if tenant is None:
        msg = f"no tenant named {name!r}"
        raise AdminError(msg)
    return tenant


async def create_tenant(session: AsyncSession, name: str, *, actor: str) -> Tenant:
    name = _name(name, "tenant name")
    tenant = Tenant(name=name)
    session.add(tenant)
    try:
        await session.flush()
    except IntegrityError:
        await session.rollback()
        msg = f"a tenant named {name!r} already exists"
        raise AdminError(msg) from None
    _audit(
        session,
        actor=actor,
        action="tenant.create",
        tenant_id=tenant.id,
        target_id=tenant.id,
        details={"name": name},
    )
    await session.commit()
    return tenant


async def create_key(
    session: AsyncSession,
    *,
    tenant_name: str,
    name: str,
    aliases: Iterable[str] = (),
    all_aliases: bool = False,
    admin: bool = False,
    expires_at: datetime | None = None,
    rpm_limit: int | None = None,
    env: Environment,
    pepper: SecretStr,
    actor: str,
) -> IssuedKey:
    """Issue a key. Only its HMAC is stored; the plain key is returned, once."""
    name = _name(name, "key name")
    scopes = _aliases(aliases, all_aliases=all_aliases)
    if not scopes and not admin:
        msg = "the key would be allowed nothing: grant --alias, --all-aliases or --admin"
        raise AdminError(msg)
    if rpm_limit is not None and rpm_limit < 1:
        msg = "the requests-per-minute limit must be at least 1"
        raise AdminError(msg)
    tenant = await _tenant(session, tenant_name)

    for _ in range(PREFIX_ATTEMPTS):
        key = generate_api_key(env)
        row = ApiKey(
            tenant_id=tenant.id,
            name=name,
            prefix=key.prefix,
            key_hash=hash_api_key(key, pepper),
            aliases=sorted(scopes),
            is_admin=admin,
            expires_at=expires_at,
            rpm_limit=rpm_limit,
        )
        try:
            # A savepoint: a prefix collision undoes only this insert.
            async with session.begin_nested():
                session.add(row)
        except IntegrityError:
            continue
        break
    else:
        msg = "could not draw an unused key prefix; try again"
        raise AdminError(msg)

    _audit(
        session,
        actor=actor,
        action="key.create",
        tenant_id=tenant.id,
        target_id=row.id,
        details={
            "prefix": key.prefix,
            "name": name,
            "aliases": sorted(scopes),
            "admin": admin,
            "expires_at": None if expires_at is None else expires_at.isoformat(),
            "rpm_limit": rpm_limit,
        },
    )
    await session.commit()
    return IssuedKey(
        key=key,
        key_id=row.id,
        tenant_name=tenant.name,
        aliases=scopes,
        admin=admin,
        expires_at=expires_at,
        rpm_limit=rpm_limit,
    )


async def revoke_key(session: AsyncSession, prefix: str, *, now: datetime, actor: str) -> ApiKey:
    """Revoke the key with ``prefix``. Running gateways stop accepting it within their
    auth cache TTL."""
    if not _PREFIX.fullmatch(prefix):
        msg = f"{prefix!r} is not a key prefix (12 hex characters, e.g. from 'keys list')"
        raise AdminError(msg)
    key = await session.scalar(select(ApiKey).where(ApiKey.prefix == prefix).with_for_update())
    if key is None:
        msg = f"no key with prefix {prefix!r}"
        raise AdminError(msg)
    if key.revoked_at is not None:
        msg = f"key {prefix} was already revoked at {key.revoked_at.isoformat()}"
        raise AdminError(msg)
    key.revoked_at = now
    _audit(
        session,
        actor=actor,
        action="key.revoke",
        tenant_id=key.tenant_id,
        target_id=key.id,
        details={"prefix": prefix},
    )
    await session.commit()
    return key


async def list_keys(session: AsyncSession, *, tenant_name: str | None = None) -> list[KeyInfo]:
    query = (
        select(ApiKey, Tenant.name)
        .join(Tenant, ApiKey.tenant_id == Tenant.id)
        .order_by(Tenant.name, ApiKey.created_at, ApiKey.prefix)
    )
    if tenant_name is not None:
        await _tenant(session, tenant_name)  # an unknown tenant is an error, not "no keys"
        query = query.where(Tenant.name == tenant_name)
    rows = (await session.execute(query)).all()
    return [
        KeyInfo(
            prefix=key.prefix,
            tenant_name=tenant,
            name=key.name,
            aliases=tuple(key.aliases),
            admin=key.is_admin,
            created_at=key.created_at,
            expires_at=key.expires_at,
            revoked_at=key.revoked_at,
            last_used_at=key.last_used_at,
            rpm_limit=key.rpm_limit,
        )
        for key, tenant in rows
    ]
