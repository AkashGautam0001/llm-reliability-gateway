"""Authentication through the real app: only the key store is faked.

Everything else is what production runs: the Bearer parsing, the router-level
dependency on every /v1 route, the error envelope, and the OpenAI SDK as a client.
"""

from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx2
import openai
import pytest
from fastapi import Depends, FastAPI

from gateway.api.dependencies import (
    RequestContextDep,
    authenticate,
    get_authenticator,
    get_providers,
)
from gateway.auth.authenticator import EXPIRED, INVALID, MISSING, REVOKED, Authenticator
from gateway.core.context import RequestContext
from gateway.main import create_app
from gateway.settings import Settings
from tests.conftest import TEST_PRINCIPAL
from tests.fakes import FakeKeyStore, FakeProvider


@pytest.fixture
def store() -> FakeKeyStore:
    return FakeKeyStore()


@pytest.fixture
def app(settings: Settings, store: FakeKeyStore) -> Iterator[FastAPI]:
    """The app *with* authentication (the shared fixture skips it), on a fake key store."""
    app = create_app(settings)
    authenticator = Authenticator(store, settings.auth, env=settings.env)
    app.dependency_overrides[get_authenticator] = lambda: authenticator
    app.dependency_overrides[get_providers] = lambda: {"mock": FakeProvider()}
    yield app
    app.dependency_overrides.clear()


@pytest.fixture
def key(settings: Settings, store: FakeKeyStore) -> str:
    return store.issue(settings.auth.key_pepper)[0]


def bearer(key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}"}


def chat(**extra: Any) -> dict[str, Any]:
    return {"model": "fast", "messages": [{"role": "user", "content": "hi"}], **extra}


def assert_refused(response: httpx2.Response, message: str) -> None:
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    assert response.headers["x-should-retry"] == "false"
    error = response.json()["error"]
    assert error["type"] == "authentication_error"
    assert error["code"] == "invalid_api_key"
    assert error["message"] == message
    assert error["request_id"] == response.headers["x-request-id"]


# --- every /v1 route is protected -------------------------------------------------------------


@pytest.mark.parametrize(
    ("method", "path"),
    [("GET", "/v1/models"), ("GET", "/v1/models/fast"), ("POST", "/v1/chat/completions")],
)
async def test_every_v1_route_needs_a_key(
    client: httpx2.AsyncClient, method: str, path: str
) -> None:
    response = await client.request(method, path, json=chat())

    assert_refused(response, MISSING)


def test_no_v1_route_escapes_authentication(app: FastAPI) -> None:
    """A route added later without the dependency fails here, not in production."""
    for route in app.routes:
        path = getattr(route, "path", "")
        if path.startswith("/v1"):
            names = {dep.call.__name__ for dep in route.dependant.dependencies}  # type: ignore[attr-defined]
            assert "authenticate" in names, f"{path} is not authenticated"


async def test_healthz_needs_no_key(client: httpx2.AsyncClient) -> None:
    assert (await client.get("/healthz")).status_code == 200


async def test_readyz_needs_no_key(app: FastAPI, client: httpx2.AsyncClient) -> None:
    app.state.readiness_probes = {}  # no datastores here; only the missing key matters

    assert (await client.get("/readyz")).status_code == 200


# --- the header -------------------------------------------------------------------------------


async def test_a_valid_key_is_let_through(client: httpx2.AsyncClient, key: str) -> None:
    response = await client.get("/v1/models", headers=bearer(key))

    assert response.status_code == 200
    assert response.json()["object"] == "list"


async def test_the_scheme_is_case_insensitive(client: httpx2.AsyncClient, key: str) -> None:
    response = await client.get("/v1/models", headers={"Authorization": f"bearer {key}"})

    assert response.status_code == 200


@pytest.mark.parametrize(
    ("header", "message"),
    [
        ("Basic dXNlcjpwYXNz", MISSING),  # not a Bearer token at all
        ("Bearer", MISSING),
        ("Bearer ", MISSING),
        ("Bearer sk-someone-elses-key", INVALID),
        ("Bearer gw_test_0123456789ab_tooshort", INVALID),
    ],
)
async def test_unusable_headers_are_refused(
    client: httpx2.AsyncClient, header: str, message: str
) -> None:
    response = await client.get("/v1/models", headers={"Authorization": header})

    assert_refused(response, message)


async def test_revoked_and_expired_keys_are_refused(
    client: httpx2.AsyncClient, settings: Settings, store: FakeKeyStore
) -> None:
    past = datetime.now(UTC) - timedelta(minutes=1)
    revoked, _ = store.issue(settings.auth.key_pepper, revoked_at=past)
    expired, _ = store.issue(settings.auth.key_pepper, expires_at=past)

    assert_refused(await client.get("/v1/models", headers=bearer(revoked)), REVOKED)
    assert_refused(await client.get("/v1/models", headers=bearer(expired)), EXPIRED)


async def test_authentication_comes_before_body_validation(client: httpx2.AsyncClient) -> None:
    """An anonymous caller learns nothing about the API, not even what a valid body is."""
    response = await client.post("/v1/chat/completions", json={"nonsense": True})

    assert_refused(response, MISSING)


async def test_with_a_key_the_body_is_validated(client: httpx2.AsyncClient, key: str) -> None:
    response = await client.post(
        "/v1/chat/completions", json={"nonsense": True}, headers=bearer(key)
    )

    assert response.status_code == 400


async def test_a_chat_completion_with_a_valid_key(client: httpx2.AsyncClient, key: str) -> None:
    response = await client.post("/v1/chat/completions", json=chat(), headers=bearer(key))

    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"]


async def test_the_openapi_schema_declares_bearer_auth(client: httpx2.AsyncClient) -> None:
    schemes = (await client.get("/openapi.json")).json()["components"]["securitySchemes"]

    assert schemes["HTTPBearer"]["scheme"] == "bearer"


# --- what the OpenAI SDK makes of it ----------------------------------------------------------


async def test_the_sdk_sends_its_api_key_as_a_bearer_token(
    client: httpx2.AsyncClient, key: str
) -> None:
    sdk = openai.AsyncOpenAI(
        api_key=key, base_url="http://testserver/v1", http_client=client, max_retries=0
    )

    completion = await sdk.chat.completions.create(**chat())

    assert completion.choices[0].message.content


async def test_the_sdk_raises_its_authentication_error(
    client: httpx2.AsyncClient,
) -> None:
    sdk = openai.AsyncOpenAI(
        api_key="gw_test_wrong", base_url="http://testserver/v1", http_client=client
    )

    with pytest.raises(openai.AuthenticationError) as exc_info:
        await sdk.models.list()

    assert exc_info.value.status_code == 401


# --- who the access log says called -----------------------------------------------------------


def test_the_access_log_names_the_caller_by_ids_only() -> None:
    context = RequestContext(request_id="r1", principal=TEST_PRINCIPAL)

    fields = context.log_fields()

    assert fields == {
        "tenant_id": str(TEST_PRINCIPAL.tenant_id),
        "key_prefix": TEST_PRINCIPAL.key_prefix,
    }


def test_the_access_log_has_caller_and_attempts_together() -> None:
    context = RequestContext(request_id="r1", principal=TEST_PRINCIPAL)
    context.record_attempt("mock", "mock-small")

    fields = context.log_fields()

    assert fields["key_prefix"] == TEST_PRINCIPAL.key_prefix
    assert fields["provider"] == "mock"


async def test_authenticating_records_the_caller_on_the_request_context(
    app: FastAPI, client: httpx2.AsyncClient, key: str, store: FakeKeyStore
) -> None:
    seen: list[RequestContext] = []

    @app.get("/v1/_whoami", dependencies=[Depends(authenticate)])
    async def whoami(context: RequestContextDep) -> dict[str, str]:
        seen.append(context)
        return {}

    response = await client.get("/v1/_whoami", headers=bearer(key))

    assert response.status_code == 200
    [context] = seen
    assert context.principal is not None
    assert context.principal.key_prefix == next(iter(store.rows))


async def test_the_unmodified_app_refuses_anonymous_calls(settings: Settings) -> None:
    """No overrides at all: the authenticator built in the lifespan does the refusing."""
    app = create_app(settings)
    transport = httpx2.ASGITransport(app=app)
    async with (
        app.router.lifespan_context(app),
        httpx2.AsyncClient(transport=transport, base_url="http://testserver") as client,
    ):
        assert_refused(await client.get("/v1/models"), MISSING)
