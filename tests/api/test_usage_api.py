"""``GET /v1/usage``: a key's own usage per day or model, the range rules, and who may
see whose. The repository is in memory here; its SQL has its own tests
(tests/db/test_usage_repository.py)."""

import dataclasses
import uuid
from collections import defaultdict
from collections.abc import AsyncIterator, Sequence
from datetime import date, timedelta
from decimal import Decimal
from typing import Any

import httpx2
import pytest
from fastapi import FastAPI
from sqlalchemy.exc import OperationalError

from gateway.api.dependencies import authenticate
from gateway.api.usage import get_usage_repository, today_utc
from gateway.auth.principal import Principal, Scopes
from gateway.usage.repository import GroupBy, UsageTotals
from tests.conftest import TEST_PRINCIPAL

URL = "/v1/usage"
TODAY = date(2026, 12, 18)
OTHER_TENANT = uuid.UUID(int=99)


@dataclasses.dataclass(frozen=True)
class Day:
    """One usage_daily row."""

    tenant_id: uuid.UUID
    key_id: uuid.UUID
    day: date
    alias: str
    requests: int = 1
    errors: int = 0
    input_tokens: int = 10
    output_tokens: int = 5
    cached_input_tokens: int = 0
    cost_usd: Decimal = Decimal("0.000001")


class MemoryUsageRepository:
    def __init__(self) -> None:
        self.days: list[Day] = []
        self.keys: dict[str, tuple[uuid.UUID, uuid.UUID]] = {}  # prefix -> (tenant, key)
        self.fail = False

    def _check(self) -> None:
        if self.fail:
            raise OperationalError("SELECT", {}, ConnectionRefusedError())

    async def key_in_tenant(self, tenant_id: uuid.UUID, prefix: str) -> uuid.UUID | None:
        self._check()
        found = self.keys.get(prefix)
        return found[1] if found is not None and found[0] == tenant_id else None

    async def totals(
        self, tenant_id: uuid.UUID, key_id: uuid.UUID, first: date, last: date, group_by: GroupBy
    ) -> Sequence[UsageTotals]:
        self._check()
        groups: dict[date | str, list[Day]] = defaultdict(list)
        for row in self.days:
            if (row.tenant_id, row.key_id) == (tenant_id, key_id) and first <= row.day <= last:
                groups[row.day if group_by is GroupBy.DAY else row.alias].append(row)
        return [
            UsageTotals(
                group=group,
                requests=sum(r.requests for r in rows),
                errors=sum(r.errors for r in rows),
                input_tokens=sum(r.input_tokens for r in rows),
                output_tokens=sum(r.output_tokens for r in rows),
                cached_input_tokens=sum(r.cached_input_tokens for r in rows),
                cost_usd=sum((r.cost_usd for r in rows), Decimal(0)),
            )
            for group, rows in sorted(groups.items(), key=lambda item: str(item[0]))
        ]


@pytest.fixture
def repository(app: FastAPI) -> MemoryUsageRepository:
    repository = MemoryUsageRepository()
    app.dependency_overrides[get_usage_repository] = lambda: repository
    app.dependency_overrides[today_utc] = lambda: TODAY
    return repository


def mine(day: date, alias: str = "fast", **totals: Any) -> Day:
    return Day(TEST_PRINCIPAL.tenant_id, TEST_PRINCIPAL.key_id, day, alias, **totals)


def as_caller(app: FastAPI, principal: Principal) -> None:
    app.dependency_overrides[authenticate] = lambda: principal


async def get(client: httpx2.AsyncClient, **params: str) -> httpx2.Response:
    return await client.get(URL, params=params)


# --- the report ----------------------------------------------------------------------------


async def test_a_key_sees_its_usage_per_day_with_the_total(
    client: httpx2.AsyncClient, repository: MemoryUsageRepository
) -> None:
    yesterday = TODAY - timedelta(days=1)
    repository.days += [
        mine(yesterday, requests=3, errors=1, cost_usd=Decimal("0.25")),
        mine(TODAY, "fast", requests=2, input_tokens=100, cost_usd=Decimal("0.000000001")),
        mine(TODAY, "smart", requests=1, output_tokens=7, cached_input_tokens=4),
    ]

    response = await get(client, **{"from": str(yesterday), "to": str(TODAY)})

    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "usage"
    assert body["key"] == TEST_PRINCIPAL.key_prefix
    assert (body["from"], body["to"], body["group_by"]) == (str(yesterday), str(TODAY), "day")
    assert body["data"] == [
        {
            "day": str(yesterday),
            "requests": 3,
            "errors": 1,
            "input_tokens": 10,
            "output_tokens": 5,
            "cached_input_tokens": 0,
            "cost_usd": "0.25",
        },
        {
            "day": str(TODAY),
            "requests": 3,
            "errors": 0,
            "input_tokens": 110,
            "output_tokens": 12,
            "cached_input_tokens": 4,
            "cost_usd": "0.000001001",  # exact decimal text, never a float
        },
    ]
    assert body["total"] == {
        "requests": 6,
        "errors": 1,
        "input_tokens": 120,
        "output_tokens": 17,
        "cached_input_tokens": 4,
        "cost_usd": "0.250001001",
    }


async def test_usage_can_be_grouped_by_model(
    client: httpx2.AsyncClient, repository: MemoryUsageRepository
) -> None:
    repository.days += [mine(TODAY, "smart"), mine(TODAY, "fast"), mine(TODAY - timedelta(1))]

    body = (await get(client, group_by="model")).json()

    assert [(e["model"], e["requests"]) for e in body["data"]] == [("fast", 2), ("smart", 1)]
    assert all("day" not in entry for entry in body["data"])
    assert body["total"]["requests"] == 3


async def test_the_default_range_is_the_last_thirty_days(
    client: httpx2.AsyncClient, repository: MemoryUsageRepository
) -> None:
    repository.days += [mine(TODAY - timedelta(days=d)) for d in (0, 29, 30)]

    body = (await get(client)).json()

    assert (body["from"], body["to"]) == (str(TODAY - timedelta(days=29)), str(TODAY))
    assert body["total"]["requests"] == 2  # day 30 is outside


async def test_no_usage_is_an_empty_report(
    client: httpx2.AsyncClient, repository: MemoryUsageRepository
) -> None:
    body = (await get(client)).json()

    assert body["data"] == []
    assert body["total"]["requests"] == 0
    assert body["total"]["cost_usd"] == "0"


# --- the range ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("params", "message"),
    [
        ({"from": "2026-12-18", "to": "2026-12-17"}, "must not be after"),
        ({"from": "2025-12-17", "to": "2026-12-18"}, "at most 366 days"),
        ({"from": "yesterday"}, "query.from"),
        ({"group_by": "hour"}, "query.group_by"),
        ({"form": "2026-12-01"}, "query.form"),  # a typo isn't silently ignored
    ],
)
async def test_bad_ranges_and_parameters_are_refused(
    client: httpx2.AsyncClient,
    repository: MemoryUsageRepository,
    params: dict[str, str],
    message: str,
) -> None:
    response = await get(client, **params)

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_request"
    assert message in response.json()["error"]["message"]


async def test_a_full_year_is_allowed(
    client: httpx2.AsyncClient, repository: MemoryUsageRepository
) -> None:
    response = await get(client, **{"from": "2025-12-18", "to": "2026-12-18"})  # 366 days

    assert response.status_code == 200


# --- whose usage ----------------------------------------------------------------------------


async def test_another_tenants_usage_is_never_included(
    client: httpx2.AsyncClient, repository: MemoryUsageRepository
) -> None:
    # Even under the caller's own key id: the tenant must match too.
    repository.days += [
        mine(TODAY),
        Day(OTHER_TENANT, TEST_PRINCIPAL.key_id, TODAY, "fast", requests=50),
        Day(TEST_PRINCIPAL.tenant_id, uuid.uuid4(), TODAY, "fast", requests=70),  # another key
    ]

    body = (await get(client)).json()

    assert body["total"]["requests"] == 1


async def test_a_key_may_name_itself(
    client: httpx2.AsyncClient, repository: MemoryUsageRepository
) -> None:
    repository.days.append(mine(TODAY))

    response = await get(client, key=TEST_PRINCIPAL.key_prefix)

    assert response.json()["total"]["requests"] == 1


async def test_only_an_admin_key_may_read_another_keys_usage(
    client: httpx2.AsyncClient, repository: MemoryUsageRepository
) -> None:
    repository.keys["aaaaaaaaaaaa"] = (TEST_PRINCIPAL.tenant_id, uuid.uuid4())

    response = await get(client, key="aaaaaaaaaaaa")

    assert response.status_code == 403
    assert response.json()["error"]["code"] == "permission_denied"


ADMIN = dataclasses.replace(TEST_PRINCIPAL, scopes=Scopes(admin=True))


async def test_an_admin_key_reads_another_key_of_its_tenant(
    app: FastAPI, client: httpx2.AsyncClient, repository: MemoryUsageRepository
) -> None:
    as_caller(app, ADMIN)
    teammate = uuid.uuid4()
    repository.keys["bbbbbbbbbbbb"] = (TEST_PRINCIPAL.tenant_id, teammate)
    repository.days += [
        mine(TODAY),
        Day(TEST_PRINCIPAL.tenant_id, teammate, TODAY, "fast", requests=4),
    ]

    body = (await get(client, key="bbbbbbbbbbbb")).json()

    assert body["key"] == "bbbbbbbbbbbb"
    assert body["total"]["requests"] == 4


async def test_an_admin_key_cant_read_another_tenants_key(
    app: FastAPI, client: httpx2.AsyncClient, repository: MemoryUsageRepository
) -> None:
    as_caller(app, ADMIN)
    theirs = uuid.uuid4()
    repository.keys["cccccccccccc"] = (OTHER_TENANT, theirs)
    repository.days.append(Day(OTHER_TENANT, theirs, TODAY, "fast", requests=9))

    other_tenant = await get(client, key="cccccccccccc")
    unknown = await get(client, key="dddddddddddd")

    # The same answer as for a key that doesn't exist: nothing about it is revealed.
    assert other_tenant.status_code == unknown.status_code == 404
    assert other_tenant.json()["error"]["code"] == "not_found"
    assert other_tenant.json()["error"]["message"] == unknown.json()["error"]["message"].replace(
        "dddddddddddd", "cccccccccccc"
    )


# --- failures ---------------------------------------------------------------------------------


async def test_with_the_database_down_usage_is_unavailable(
    client: httpx2.AsyncClient, repository: MemoryUsageRepository
) -> None:
    repository.fail = True

    response = await get(client)

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "usage_unavailable"


@pytest.fixture
async def anonymous(settings: Any) -> AsyncIterator[httpx2.AsyncClient]:
    from gateway.main import create_app

    app = create_app(settings)  # without skip_auth: the real authentication
    transport = httpx2.ASGITransport(app=app)
    async with (
        app.router.lifespan_context(app),
        httpx2.AsyncClient(transport=transport, base_url="http://testserver") as client,
    ):
        yield client


async def test_usage_needs_an_api_key(anonymous: httpx2.AsyncClient) -> None:
    response = await anonymous.get(URL)

    assert response.status_code == 401
