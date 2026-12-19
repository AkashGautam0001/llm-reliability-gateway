"""Our own parts failing: Redis, PostgreSQL, a gateway instance, a bad config."""

import asyncio
import json
import time
from collections import Counter
from collections.abc import Callable, Iterator
from typing import Any

import httpx2
import pytest

from tests.chaos.stack import (
    CHAT,
    GATEWAY,
    GATEWAY_B,
    Caller,
    ComposeError,
    Mock,
    Outcome,
    Stack,
    candidates,
    eventually,
    latency_ms,
    success_rate,
)

pytestmark = pytest.mark.chaos
Evidence = dict[str, Any]
MakeCaller = Callable[..., Caller]


async def readiness(http: httpx2.AsyncClient) -> Evidence:
    response = await http.get(f"{GATEWAY}/readyz")
    return {"status": response.status_code, "checks": response.json()["checks"]}


@pytest.fixture(params=["stopped", "hanging"])
def toggle_redis(request: pytest.FixtureRequest, stack: Stack) -> Iterator[Callable[[], None]]:
    """Breaks Redis, then repairs it: refusing connections, or (worse) accepting them and
    never answering."""
    down, up = {"stopped": ("stop", "start"), "hanging": ("pause", "unpause")}[request.param]
    broken = False

    def toggle() -> None:
        nonlocal broken
        stack.compose(up if broken else down, "redis")
        broken = not broken

    yield toggle
    if broken:
        toggle()


@pytest.mark.scenario(
    8, "Redis unavailable", "Budgets fail closed; cache and rate limits degrade; then recovery"
)
async def test_redis_down(
    stack: Stack,
    ordinary: Caller,
    caller: MakeCaller,
    http: httpx2.AsyncClient,
    toggle_redis: Callable[[], None],
    evidence: Evidence,
) -> None:
    budgeted = caller(stack.new_key(daily_usd="100"))
    limited = caller(stack.new_key(rpm=40))
    cacheable = {**CHAT, "model": "cached", "temperature": 0}
    for known in (ordinary, budgeted, limited):
        assert (await known()).status == 200
    assert (await ordinary(cacheable)).headers["x-cache"] == "MISS"
    assert (await ordinary(cacheable)).headers["x-cache"] == "HIT"

    await asyncio.to_thread(toggle_redis)
    outcomes = [await ordinary() for _ in range(30)]
    at_once = await ordinary.many(40)
    uncached = await ordinary(cacheable)
    refused = await budgeted()
    idempotent = await ordinary(idempotency_key="chaos")
    burst = await limited.many(40)
    ready = await readiness(http)

    admitted = sum(outcome.status == 200 for outcome in burst)
    evidence["plain_requests"] = {
        "success_rate": success_rate(outcomes),
        "latency_ms": latency_ms(outcomes),
    }
    evidence["40_plain_requests_at_once"] = {
        "statuses": Counter(str(outcome.status) for outcome in at_once),
        "latency_ms": latency_ms(at_once),
    }
    evidence["cacheable_request"] = [uncached.status, uncached.headers.get("x-cache")]
    evidence["request_on_a_budget"] = [refused.status, refused.error_code]
    evidence["request_with_an_idempotency_key"] = [idempotent.status, idempotent.error_code]
    evidence["burst_statuses"] = Counter(str(outcome.status) for outcome in burst)
    evidence["admitted_of_a_burst_of_40_at_rpm_40"] = admitted
    evidence["readyz"] = ready
    assert success_rate(outcomes) == 1.0
    assert success_rate(at_once) == 1.0  # looking for Redis must not get in the providers' way
    assert (uncached.status, uncached.headers.get("x-cache")) == (200, "MISS")
    assert (refused.status, refused.error_code) == (503, "budget_unavailable")
    assert (idempotent.status, idempotent.error_code) == (503, "idempotency_unavailable")
    assert 10 <= admitted <= 13  # each instance limits on its own, at a quarter of the limit
    assert ready["status"] == 503
    assert ready["checks"]["postgres"] == "ok"
    assert ready["checks"]["redis"] != "ok"

    await asyncio.to_thread(toggle_redis)

    async def recovered() -> bool:
        return (await budgeted()).status == 200 and (await readiness(http))["status"] == 200

    evidence["recovered_after_s"] = await eventually(recovered, within_s=20)


@pytest.mark.scenario(
    9, "PostgreSQL unavailable", "Known keys are served; usage events wait, none are lost"
)
async def test_postgres_down(
    stack: Stack,
    ordinary: Caller,
    caller: MakeCaller,
    http: httpx2.AsyncClient,
    evidence: Evidence,
) -> None:
    _, env, prefix, _ = ordinary.key.split("_", 3)  # gw_<env>_<prefix>_<secret>
    strangers = [caller(f"gw_{env}_{number:012x}_{'x' * 43}") for number in range(40)]
    count = (
        "SELECT count(*) FROM usage_events e JOIN api_keys k ON k.id = e.key_id "  # noqa: S608
        f"WHERE k.prefix = '{prefix}'"  # our own value
    )
    assert (await ordinary()).status == 200  # the key is now cached, for 30 s

    await asyncio.to_thread(stack.compose, "stop", "postgres")
    try:
        outcomes = [await ordinary() for _ in range(50)]
        unknown, at_once = await asyncio.gather(
            asyncio.gather(*(stranger() for stranger in strangers)), ordinary.many(40)
        )
        outcomes += at_once
        ready = await readiness(http)
        groups = await asyncio.to_thread(stack.redis, "--json", "XINFO", "GROUPS", "usage:events")
    finally:
        await asyncio.to_thread(stack.compose, "start", "postgres")

    async def written() -> bool:
        try:
            return int(await asyncio.to_thread(stack.sql, count)) >= len(outcomes) + 1
        except ComposeError:  # still starting
            return False

    [group] = json.loads(groups)
    evidence["unknown_keys"] = Counter(f"{o.status} {o.error_code}" for o in unknown)
    evidence["served_beside_40_unknown_keys"] = {
        "success_rate": success_rate(at_once),
        "latency_ms": latency_ms(at_once),
    }
    evidence["requests_during_the_outage"] = len(outcomes)
    evidence["success_rate"] = success_rate(outcomes)
    evidence["latency_ms"] = latency_ms(outcomes)
    evidence["readyz"] = ready
    evidence["events_waiting_in_redis"] = group["pending"] + (group["lag"] or 0)
    evidence["all_written_s_after_restart"] = await eventually(written, within_s=60)
    evidence["events_written"] = int(stack.sql(count))
    assert success_rate(outcomes) == 1.0
    assert ready["status"] == 503
    assert ready["checks"]["redis"] == "ok"
    assert evidence["events_waiting_in_redis"] >= len(outcomes)
    assert evidence["events_written"] == len(outcomes) + 1  # none lost, none twice


@pytest.mark.slow
@pytest.mark.scenario(
    15, "Gateway instance killed under load", "The other serves on; its reservations are reaped"
)
async def test_gateway_killed(
    stack: Stack,
    http: httpx2.AsyncClient,
    caller: MakeCaller,
    primary: Mock,
    evidence: Evidence,
) -> None:
    stack.configure(aliases={"chat": candidates("mock", total_s=20)})
    primary.faults(latency_ms=10_000)  # for the request that will be in flight
    # Room for one request's worst case, not for two.
    on_budget = {**CHAT, "max_tokens": 1000}
    key = stack.new_key(daily_usd="0.015")
    doomed, survivor = caller(key, GATEWAY), caller(key, GATEWAY_B)
    load_key = stack.new_key()
    steady = {**CHAT, "model": "other"}  # served by the healthy provider
    stop = asyncio.Event()
    answered: list[Outcome] = []
    failovers = 0

    async def client(index: int) -> None:
        """A client of both instances: if one can't be reached, it tries the other, as a
        load balancer would. Every call must be answered in the end."""
        nonlocal failovers
        order = [GATEWAY, GATEWAY_B] if index % 2 else [GATEWAY_B, GATEWAY]
        while not stop.is_set():
            try:
                answered.append(await caller(load_key, order[0])(steady))
            except httpx2.TransportError:
                failovers += 1
                order.reverse()
                answered.append(await caller(load_key, order[0])(steady))
            await asyncio.sleep(0.02)

    deadline_s, margin_s = 12.0, 3.0  # the margin is set in compose.yml
    async with asyncio.TaskGroup() as group:
        for index in range(20):
            group.create_task(client(index))
        await asyncio.sleep(1)
        in_flight = asyncio.create_task(doomed(on_budget, x_request_deadline=str(deadline_s)))
        reserved_at = time.monotonic()
        await asyncio.sleep(0.5)
        blocked = await survivor(on_budget)
        await asyncio.to_thread(stack.compose, "kill", "gateway")
        killed_after_s = time.monotonic() - reserved_at
        with pytest.raises(httpx2.TransportError):
            await in_flight
        primary.reset()

        async def released() -> bool:
            return (await survivor(on_budget)).status == 200

        try:
            await eventually(released, within_s=deadline_s + margin_s + 10)
            released_after_s = time.monotonic() - reserved_at
        finally:
            stop.set()
            await asyncio.to_thread(stack.compose, "start", "gateway")

    async def restarted() -> bool:
        try:
            return bool((await readiness(http))["status"] == 200)
        except httpx2.TransportError:
            return False

    await eventually(restarted, within_s=30)

    evidence["requests_answered"] = len(answered)
    evidence["success_rate"] = success_rate(answered)
    evidence["connections_lost"] = failovers
    evidence["latency_ms"] = latency_ms(answered)
    evidence["killed_s_after_the_reservation"] = round(killed_after_s, 1)
    evidence["second_request_while_reserved"] = [blocked.status, blocked.error_code]
    evidence["reservation_expires_after_s"] = deadline_s + margin_s
    evidence["budget_free_again_after_s"] = round(released_after_s, 1)
    assert killed_after_s < 10, "the request had finished: nothing was left reserved"
    assert success_rate(answered) == 1.0
    assert failovers > 0
    assert (blocked.status, blocked.error_code) == (429, "budget_exceeded")
    assert released_after_s > deadline_s + margin_s - 1  # not while it might still settle
    assert "budget_reservation_reaped" in stack.logs("gateway-b")


@pytest.mark.scenario(16, "Bad config pushed", "Rejected; the old config stays active")
async def test_bad_config(stack: Stack, ordinary: Caller, evidence: Evidence) -> None:
    good = stack.configure()
    unknown_provider = {
        "version": good + 1,
        "aliases": {"chat": candidates("opnai")},
        "models": {"opnai": {"mock-small": {"context_window": 1000}}},
    }
    bad = {
        "not_yaml": "version: [",
        "unknown_provider": json.dumps(unknown_provider),
        "empty": "",
    }
    load = asyncio.create_task(ordinary.at_rate(50, 4))
    answers = {}
    for name, text in bad.items():
        stack.write_routing(text)
        response = await asyncio.to_thread(stack.reload, GATEWAY)
        answers[name] = (response.status_code, response.json()["error"]["code"])
        await asyncio.sleep(0.5)
    outcomes = await load
    version = await asyncio.to_thread(stack.configure)  # and a good one is accepted again

    rejected = await ordinary.metric("gateway_config_reloads_total", outcome="rejected")
    evidence["answers"] = {name: list(answer) for name, answer in answers.items()}
    evidence["requests_meanwhile"] = len(outcomes)
    evidence["success_rate"] = success_rate(outcomes)
    evidence["rejected_metric"] = rejected
    assert set(answers.values()) == {(422, "invalid_config")}
    assert success_rate(outcomes) == 1.0
    assert {outcome.served_by for outcome in outcomes} == {"mock"}
    assert rejected >= len(bad)
    assert version == good + 1
