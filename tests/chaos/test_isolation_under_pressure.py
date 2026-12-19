"""Tenants pushing against each other and against their limits, across both instances."""

import asyncio
import time
from collections.abc import Callable
from decimal import Decimal
from typing import Any

import pytest

from tests.chaos.stack import (
    CHAT,
    GATEWAY,
    GATEWAY_B,
    Caller,
    Mock,
    Stack,
    latency_ms,
    success_rate,
)

pytestmark = pytest.mark.chaos
Evidence = dict[str, Any]
MakeCaller = Callable[..., Caller]


@pytest.mark.scenario(11, "Burst above the limit", "Offender throttled, others unaffected")
async def test_noisy_neighbour(
    stack: Stack, caller: MakeCaller, ordinary: Caller, evidence: Evidence
) -> None:
    rpm, burst = 30, 300
    key = stack.new_key(rpm=rpm)
    offenders = [caller(key, url) for url in (GATEWAY, GATEWAY_B)]
    alone = await ordinary.at_rate(20, 3)

    neighbour = asyncio.create_task(ordinary.at_rate(20, 3))
    started = time.monotonic()
    bursts = await asyncio.gather(*(offender.many(burst // 2) for offender in offenders))
    took_s = time.monotonic() - started
    others = await neighbour

    outcomes = [outcome for each in bursts for outcome in each]
    admitted = [outcome for outcome in outcomes if outcome.status == 200]
    throttled = [outcome for outcome in outcomes if outcome.status != 200]
    evidence["limit_per_minute"] = rpm
    evidence["burst"] = burst
    evidence["admitted"] = len(admitted)
    evidence["neighbour_success_rate"] = success_rate(others)
    evidence["neighbour_latency_ms_alone"] = latency_ms(alone)
    evidence["neighbour_latency_ms_during_the_burst"] = latency_ms(others)
    # The bucket, plus what trickled in meanwhile: one limit for both instances.
    assert rpm <= len(admitted) <= rpm + took_s * rpm / 60 + 1
    assert {(o.status, o.error_code) for o in throttled} == {(429, "rate_limited")}
    assert all(int(outcome.headers["retry-after"]) > 0 for outcome in throttled)
    assert success_rate(others) == 1.0


@pytest.mark.scenario(12, "Cross-tenant cache probe", "No hit")
async def test_cache_probe(
    stack: Stack, caller: MakeCaller, primary: Mock, evidence: Evidence
) -> None:
    key = stack.new_key()
    victim = caller(stack.new_key())
    prober, prober_elsewhere = caller(key), caller(key, GATEWAY_B)
    secret = {
        "model": "cached",
        "temperature": 0,
        "messages": [{"role": "user", "content": "Our unannounced price is 42"}],
    }

    stored, repeated = await victim(secret), await victim(secret)
    probes = [await prober(secret), await prober(secret), await prober_elsewhere(secret)]

    evidence["victim"] = [stored.headers["x-cache"], repeated.headers["x-cache"]]
    evidence["prober"] = [probe.headers["x-cache"] for probe in probes]
    evidence["provider_calls"] = primary.stats()["requests"]
    assert evidence["victim"] == ["MISS", "HIT"]
    # The second and third find the prober's own entry, made by its first.
    assert evidence["prober"] == ["MISS", "HIT", "HIT"]
    assert evidence["provider_calls"] == 2  # one real answer for each tenant


@pytest.mark.scenario(13, "Concurrent requests at the budget cap", "No overshoot")
async def test_budget_cap(
    stack: Stack, caller: MakeCaller, primary: Mock, evidence: Evidence
) -> None:
    cap = Decimal("0.0117")
    key = stack.new_key(daily_usd=str(cap))
    primary.faults(latency_ms=500)  # so that all of them are in flight together
    # The mock echoes the prompt, so the answer fills max_tokens and each request costs
    # about its worst case, 0.00115: nine or ten fit.
    body = {
        **CHAT,
        "max_tokens": 100,
        "messages": [{"role": "user", "content": "word " * 150}],
    }

    bursts = await asyncio.gather(
        *(caller(key, url).many(30, body) for url in (GATEWAY, GATEWAY_B))
    )

    outcomes = [outcome for each in bursts for outcome in each]
    admitted = [outcome for outcome in outcomes if outcome.status == 200]
    refused = [outcome for outcome in outcomes if outcome.status != 200]
    spent = sum((Decimal(outcome.headers["x-cost-usd"]) for outcome in admitted), Decimal(0))
    evidence["cap_usd"] = str(cap)
    evidence["requests"] = len(outcomes)
    evidence["admitted"] = len(admitted)
    evidence["spent_usd"] = str(spent)
    evidence["share_of_the_cap_used"] = round(float(spent / cap), 3)
    evidence["provider_calls"] = primary.stats()["requests"]
    assert spent <= cap
    assert spent > cap * Decimal("0.8")  # it isn't safe by refusing everything
    assert {(o.status, o.error_code) for o in refused} == {(429, "budget_exceeded")}
    assert evidence["provider_calls"] == len(admitted)  # refused before any call
