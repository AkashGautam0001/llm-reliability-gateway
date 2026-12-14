"""Authorisation through the real app: which key may call and see which alias.

Only the key store is faked. The routing config is the shipped one, with the aliases
``fast`` and ``smart``; ``nope`` is an alias that doesn't exist.
"""

from collections.abc import Iterator
from typing import Any

import httpx2
import pytest
from fastapi import Depends, FastAPI

from gateway.api.dependencies import AdminDep, get_authenticator, get_providers, require_admin
from gateway.auth.authenticator import Authenticator
from gateway.auth.principal import ALL_ALIASES
from gateway.main import create_app
from gateway.settings import Settings
from tests.fakes import FakeKeyStore, FakeProvider

KEYS: dict[str, dict[str, Any]] = {
    "all": {"aliases": frozenset({ALL_ALIASES})},
    "fast-only": {"aliases": frozenset({"fast"})},
    "smart-only": {"aliases": frozenset({"smart"})},
    "fast+nope": {"aliases": frozenset({"fast", "nope"})},
    "none": {"aliases": frozenset()},
    "admin": {"aliases": frozenset(), "is_admin": True},
}

# (key, alias) -> status, for both POST /v1/chat/completions and GET /v1/models/{alias}.
# Not allowed is 403 even when the alias doesn't exist: a key learns nothing about
# aliases outside its scope. Allowed but unknown is the usual 404.
MATRIX = {
    ("all", "fast"): 200, ("all", "smart"): 200, ("all", "nope"): 404,
    ("fast-only", "fast"): 200, ("fast-only", "smart"): 403, ("fast-only", "nope"): 403,
    ("smart-only", "fast"): 403, ("smart-only", "smart"): 200, ("smart-only", "nope"): 403,
    ("fast+nope", "fast"): 200, ("fast+nope", "smart"): 403, ("fast+nope", "nope"): 404,
    ("none", "fast"): 403, ("none", "smart"): 403, ("none", "nope"): 403,
    ("admin", "fast"): 403, ("admin", "smart"): 403, ("admin", "nope"): 403,
}  # fmt: skip

LISTED = {
    "all": ["fast", "smart"],
    "fast-only": ["fast"],
    "smart-only": ["smart"],
    "fast+nope": ["fast"],  # only aliases that exist are listed
    "none": [],
    "admin": [],
}


@pytest.fixture
def keys(settings: Settings, store: FakeKeyStore) -> dict[str, str]:
    return {name: store.issue(settings.auth.key_pepper, **opts)[0] for name, opts in KEYS.items()}


@pytest.fixture
def store() -> FakeKeyStore:
    return FakeKeyStore()


@pytest.fixture
def app(settings: Settings, store: FakeKeyStore) -> Iterator[FastAPI]:
    app = create_app(settings)
    authenticator = Authenticator(store, settings.auth, env=settings.env)
    app.dependency_overrides[get_authenticator] = lambda: authenticator
    app.dependency_overrides[get_providers] = lambda: {"mock": FakeProvider()}
    yield app
    app.dependency_overrides.clear()


def as_key(key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}"}


def test_the_matrix_covers_every_key_and_alias() -> None:
    assert {key for key, _ in MATRIX} == set(KEYS) == set(LISTED)
    assert len(MATRIX) == len(KEYS) * 3


@pytest.mark.parametrize(("key", "alias"), sorted(MATRIX))
async def test_chat_completions(
    client: httpx2.AsyncClient, keys: dict[str, str], key: str, alias: str
) -> None:
    body = {"model": alias, "messages": [{"role": "user", "content": "hi"}]}

    response = await client.post("/v1/chat/completions", json=body, headers=as_key(keys[key]))

    assert response.status_code == MATRIX[key, alias]
    if response.status_code == 403:
        assert response.json()["error"]["code"] == "alias_not_allowed"
        assert response.json()["error"]["type"] == "permission_error"


@pytest.mark.parametrize(("key", "alias"), sorted(MATRIX))
async def test_retrieve_model(
    client: httpx2.AsyncClient, keys: dict[str, str], key: str, alias: str
) -> None:
    response = await client.get(f"/v1/models/{alias}", headers=as_key(keys[key]))

    assert response.status_code == MATRIX[key, alias]


@pytest.mark.parametrize("key", sorted(LISTED))
async def test_models_list_shows_only_what_the_key_may_use(
    client: httpx2.AsyncClient, keys: dict[str, str], key: str
) -> None:
    response = await client.get("/v1/models", headers=as_key(keys[key]))

    assert response.status_code == 200
    assert [model["id"] for model in response.json()["data"]] == LISTED[key]


async def test_a_streaming_request_is_refused_before_any_stream_starts(
    client: httpx2.AsyncClient, keys: dict[str, str]
) -> None:
    body = {"model": "smart", "stream": True, "messages": [{"role": "user", "content": "hi"}]}

    response = await client.post(
        "/v1/chat/completions", json=body, headers=as_key(keys["fast-only"])
    )

    assert response.status_code == 403
    assert response.headers["content-type"].startswith("application/json")


async def test_a_refusal_makes_no_upstream_call(
    app: FastAPI, client: httpx2.AsyncClient, keys: dict[str, str]
) -> None:
    provider = FakeProvider()
    app.dependency_overrides[get_providers] = lambda: {"mock": provider}
    body = {"model": "smart", "messages": [{"role": "user", "content": "hi"}]}

    await client.post("/v1/chat/completions", json=body, headers=as_key(keys["fast-only"]))

    assert provider.calls == []


# --- admin-only endpoints ---------------------------------------------------------------------


@pytest.fixture
def admin_route(app: FastAPI) -> str:
    @app.get("/v1/_admin/whoami", dependencies=[Depends(require_admin)])
    async def whoami(caller: AdminDep) -> dict[str, str]:
        return {"tenant": caller.tenant_name}

    return "/v1/_admin/whoami"


async def test_an_admin_key_reaches_admin_endpoints(
    client: httpx2.AsyncClient, keys: dict[str, str], admin_route: str
) -> None:
    response = await client.get(admin_route, headers=as_key(keys["admin"]))

    assert response.status_code == 200
    assert response.json() == {"tenant": "acme"}


@pytest.mark.parametrize("key", ["all", "fast-only", "none"])
async def test_other_keys_are_refused_from_admin_endpoints(
    client: httpx2.AsyncClient, keys: dict[str, str], admin_route: str, key: str
) -> None:
    response = await client.get(admin_route, headers=as_key(keys[key]))

    assert response.status_code == 403
    assert response.json()["error"]["code"] == "permission_denied"


async def test_admin_endpoints_still_need_a_key(
    client: httpx2.AsyncClient, admin_route: str
) -> None:
    assert (await client.get(admin_route)).status_code == 401
