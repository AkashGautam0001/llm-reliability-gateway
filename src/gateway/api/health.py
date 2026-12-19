"""Health probes: liveness (``/healthz``) and readiness (``/readyz``).

They answer different questions. Liveness: is this process stuck, should it be
restarted? Readiness: can it serve traffic right now, should the load balancer send it
any? A gateway whose Redis is down is alive (restarting it would not bring Redis back)
but not ready.
"""

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from typing import Literal

from fastapi import APIRouter, Request, Response, status
from pydantic import BaseModel

from gateway.core.logging import get_logger

router = APIRouter(tags=["health"])
log = get_logger("gateway.health")

# A dependency check: returns once the dependency answered, raises if it did not.
ReadinessProbe = Callable[[], Awaitable[None]]
CheckStatus = Literal["ok", "failed"]


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"


class ReadinessResponse(BaseModel):
    status: Literal["ready", "not_ready", "draining"]
    checks: dict[str, CheckStatus]


@router.get("/healthz")
async def healthz() -> HealthResponse:
    """Return 200 while the process can serve requests.

    It deliberately checks no dependencies: a liveness probe that fails when Redis
    is down would make the orchestrator restart healthy gateways for nothing.
    """
    return HealthResponse()


@router.get(
    "/readyz",
    responses={status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ReadinessResponse}},
)
async def readyz(request: Request, response: Response) -> ReadinessResponse:
    """Return 200 when every dependency answers, 503 naming the ones that don't.

    The checks run concurrently, each under its own timeout, so the probe answers
    within one timeout however many dependencies hang.

    While the gateway shuts down it is 503 ``draining``, with no checks made.
    """
    if request.app.state.draining:
        # Whatever the dependencies say: this instance is about to go away.
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return ReadinessResponse(status="draining", checks={})
    probes: Mapping[str, ReadinessProbe] = request.app.state.readiness_probes
    timeout_s: float = request.app.state.settings.readiness.timeout_s
    results = await asyncio.gather(
        *(_check(name, probe, timeout_s) for name, probe in probes.items())
    )
    checks = dict(zip(probes, results, strict=True))
    if all(result == "ok" for result in results):
        return ReadinessResponse(status="ready", checks=checks)
    response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return ReadinessResponse(status="not_ready", checks=checks)


async def _check(name: str, probe: ReadinessProbe, timeout_s: float) -> CheckStatus:
    try:
        async with asyncio.timeout(timeout_s):
            await probe()
    except Exception as exc:  # any failure, of any kind, means "not ready"
        # Only the type: a driver's message can echo connection details. The body says
        # just "failed", so an unauthenticated caller learns nothing about the network.
        log.warning("readiness_check_failed", check=name, error_type=type(exc).__name__)
        return "failed"
    return "ok"
