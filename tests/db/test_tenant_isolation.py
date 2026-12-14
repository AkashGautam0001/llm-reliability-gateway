"""Tenant isolation: two tenants, the real app, the real key store on PostgreSQL.

Cross-tenant leakage is the worst bug this gateway could have, so these tests lock it
down before rate limits, budgets and the cache add more per-tenant state. Keys are
issued through the same admin service the CLI uses; only the LLM providers are faked.

The two tenants are deliberately alike (a key with the same name each, both active),
so nothing but the key itself can tell them apart.
"""

import asyncio
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import httpx2
import pytest
from fastapi import Depends, FastAPI
from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from gateway.admin import service
from gateway.api.dependencies import AdminDep, PrincipalDep, authenticate, get_providers
from gateway.auth.keys import parse_api_key
from gateway.db import Tenant
from gateway.main import create_app
from gateway.settings import DatabaseSettings, Settings
from tests.fakes import FakeProvider

WHOAMI = "/v1/_test/whoami"
ADMIN = "/v1/_test/admin"


@dataclass(frozen=True)
class Issued:
    tenant_id: uuid.UUID
    key: str

    @property
    def prefix(self) -> str:
        return parse_api_key(self.key).prefix

    @property
    def secret(self) -> str:
        return parse_api_key(self.key).secret


@pytest.fixture
def settings(migrated_dsn: str) -> Settings:
    return Settings(_env_file=None, env="test", database=DatabaseSettings(dsn=migrated_dsn))  # type: ignore[arg-type]


@pytest.fixture
async def tenants(
    sessions: async_sessionmaker[AsyncSession], settings: Settings
) -> dict[str, Issued]:
    """acme may use `fast` and is an admin; globex may use `smart` and is not."""
    issued = {}
    grants: dict[str, dict[str, Any]] = {
        "acme": {"aliases": ["fast"], "admin": True},
        "globex": {"aliases": ["smart"], "admin": False},
    }
    async with sessions() as session:
        for name, grant in grants.items():
            tenant = await service.create_tenant(session, name, actor="test")
            key = await service.create_key(
                session,
                tenant_name=name,
                name="production",  # the same key name in both tenants
                env=settings.env,
                pepper=settings.auth.key_pepper,
                actor="test",
                **grant,
            )
            issued[name] = Issued(tenant.id, key.plaintext)
    return issued


@pytest.fixture
def app(settings: Settings, tenants: dict[str, Issued]) -> Iterator[FastAPI]:
    """The real app, authentication included, plus two probe routes for these tests."""
    app = create_app(settings)
    app.dependency_overrides[get_providers] = lambda: {"mock": FakeProvider()}

    @app.get(WHOAMI, dependencies=[Depends(authenticate)])
    async def whoami(principal: PrincipalDep) -> dict[str, str]:
        return {"tenant_id": str(principal.tenant_id), "tenant": principal.tenant_name}

    @app.get(ADMIN)
    async def admin_only(principal: AdminDep) -> dict[str, str]:
        return {"tenant": principal.tenant_name}

    yield app
    app.dependency_overrides.clear()


def bearer(key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}"}


async def whoami(client: httpx2.AsyncClient, key: str, **headers: str) -> httpx2.Response:
    return await client.get(WHOAMI, headers=bearer(key) | headers)


def chat(alias: str) -> dict[str, Any]:
    return {"model": alias, "messages": [{"role": "user", "content": "hi"}]}


# --- a key belongs to exactly one tenant ------------------------------------------------------


@pytest.mark.parametrize("name", ["acme", "globex"])
async def test_each_key_resolves_to_its_own_tenant(
    client: httpx2.AsyncClient, tenants: dict[str, Issued], name: str
) -> None:
    response = await whoami(client, tenants[name].key)

    assert response.status_code == 200
    assert response.json() == {"tenant_id": str(tenants[name].tenant_id), "tenant": name}


@pytest.mark.parametrize(("secret_of", "prefix_of"), [("acme", "globex"), ("globex", "acme")])
async def test_a_secret_under_the_other_tenants_prefix_is_refused(
    client: httpx2.AsyncClient, tenants: dict[str, Issued], secret_of: str, prefix_of: str
) -> None:
    """A spliced key is checked against the prefix's row, whose hash covers the whole key."""
    spliced = f"gw_test_{tenants[prefix_of].prefix}_{tenants[secret_of].secret}"

    response = await whoami(client, spliced)

    assert response.status_code == 401
    assert response.json()["error"]["message"] == "Invalid API key."


@pytest.mark.parametrize(
    "header",
    [
        {"X-Tenant-Id": "globex"},
        {"X-Tenant": "globex"},
        {"OpenAI-Organization": "globex"},
        {"OpenAI-Project": "globex"},
    ],
)
async def test_headers_cannot_claim_another_tenant(
    client: httpx2.AsyncClient, tenants: dict[str, Issued], header: dict[str, str]
) -> None:
    """The tenant comes from the key, and from nothing else the client sends."""
    response = await whoami(client, tenants["acme"].key, **header)

    assert response.json()["tenant"] == "acme"


async def test_interleaved_requests_never_get_each_others_tenant(
    client: httpx2.AsyncClient, tenants: dict[str, Issued]
) -> None:
    """Many concurrent requests from both tenants, through a shared key cache and shared
    request handling: each answer must belong to the key that asked."""
    order = ["acme", "globex"] * 50

    responses = await asyncio.gather(*(whoami(client, tenants[name].key) for name in order))

    assert [r.json()["tenant"] for r in responses] == order


# --- scopes are per key, never shared ---------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "alias", "status"),
    [
        ("acme", "fast", 200),
        ("acme", "smart", 403),
        ("globex", "smart", 200),
        ("globex", "fast", 403),
    ],
)
async def test_each_tenant_gets_only_its_own_aliases(
    client: httpx2.AsyncClient, tenants: dict[str, Issued], name: str, alias: str, status: int
) -> None:
    response = await client.post(
        "/v1/chat/completions", json=chat(alias), headers=bearer(tenants[name].key)
    )

    assert response.status_code == status


async def test_one_tenants_use_does_not_widen_the_others_scopes(
    client: httpx2.AsyncClient, tenants: dict[str, Issued]
) -> None:
    """With acme's key cached, globex is still refused acme's alias, and vice versa."""
    for _ in range(3):
        for name, other_alias in [("acme", "smart"), ("globex", "fast")]:
            await client.get("/v1/models", headers=bearer(tenants[name].key))
            response = await client.post(
                "/v1/chat/completions", json=chat(other_alias), headers=bearer(tenants[name].key)
            )
            assert response.status_code == 403


@pytest.mark.parametrize(("name", "listed"), [("acme", ["fast"]), ("globex", ["smart"])])
async def test_each_tenant_lists_only_its_own_models(
    client: httpx2.AsyncClient, tenants: dict[str, Issued], name: str, listed: list[str]
) -> None:
    response = await client.get("/v1/models", headers=bearer(tenants[name].key))

    assert [model["id"] for model in response.json()["data"]] == listed


@pytest.mark.parametrize(("name", "alias"), [("acme", "smart"), ("globex", "fast")])
async def test_the_other_tenants_model_cannot_be_retrieved(
    client: httpx2.AsyncClient, tenants: dict[str, Issued], name: str, alias: str
) -> None:
    response = await client.get(f"/v1/models/{alias}", headers=bearer(tenants[name].key))

    assert response.status_code == 403


async def test_admin_rights_stay_with_their_tenant(
    client: httpx2.AsyncClient, tenants: dict[str, Issued]
) -> None:
    acme = await client.get(ADMIN, headers=bearer(tenants["acme"].key))
    globex = await client.get(ADMIN, headers=bearer(tenants["globex"].key))

    assert (acme.status_code, acme.json()) == (200, {"tenant": "acme"})
    assert globex.status_code == 403


# --- one tenant's lifecycle never touches the other -------------------------------------------


async def test_revoking_one_tenants_key_leaves_the_other_working(
    client: httpx2.AsyncClient,
    tenants: dict[str, Issued],
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    async with sessions() as session:
        await service.revoke_key(
            session, tenants["acme"].prefix, now=datetime.now(UTC), actor="test"
        )

    assert (await whoami(client, tenants["acme"].key)).status_code == 401
    assert (await whoami(client, tenants["globex"].key)).status_code == 200


async def test_deleting_one_tenant_leaves_the_other_working(
    client: httpx2.AsyncClient,
    tenants: dict[str, Issued],
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    async with sessions() as session:
        await session.execute(delete(Tenant).where(Tenant.name == "globex"))
        await session.commit()

    assert (await whoami(client, tenants["globex"].key)).status_code == 401
    assert (await whoami(client, tenants["acme"].key)).json()["tenant"] == "acme"


async def test_listing_one_tenants_keys_shows_none_of_the_others(
    tenants: dict[str, Issued], sessions: async_sessionmaker[AsyncSession]
) -> None:
    async with sessions() as session:
        listed = {
            name: {k.prefix for k in await service.list_keys(session, tenant_name=name)}
            for name in tenants
        }

    assert listed == {name: {issued.prefix} for name, issued in tenants.items()}


async def test_each_tenants_keys_are_used_and_recorded_separately(
    client: httpx2.AsyncClient,
    tenants: dict[str, Issued],
    sessions: async_sessionmaker[AsyncSession],
    app: FastAPI,
) -> None:
    """Only acme calls: only acme's key gets a last_used_at."""
    await whoami(client, tenants["acme"].key)
    await app.state.authenticator.aclose()  # wait for the background write

    async with sessions() as session:
        used = {k.tenant_name: k.last_used_at is not None for k in await service.list_keys(session)}

    assert used == {"acme": True, "globex": False}
