"""``GET /metrics``: the gateway's metrics, for Prometheus to scrape.

No API key, like the health probes, and never shed under load: an overloaded gateway is
the one whose metrics matter most. It shows traffic and spend per alias, though, so keep
it off the public internet (block the path at the edge).
"""

import asyncio
from typing import Final

from fastapi import APIRouter, Request, Response
from redis.exceptions import RedisError

from gateway.core.logging import get_logger
from gateway.settings import Settings
from gateway.telemetry.metrics import CONTENT_TYPE_LATEST, GatewayMetrics
from gateway.usage.lag import pipeline_lag_s

router = APIRouter(tags=["metrics"])
log = get_logger("gateway.metrics")

# Well under Prometheus's own scrape timeout (10 s by default).
LAG_TIMEOUT_S: Final = 1.0


@router.get("/metrics", include_in_schema=False)
async def metrics(request: Request) -> Response:
    collected: GatewayMetrics = request.app.state.metrics
    body = collected.render(usage_lag_s=await _usage_lag_s(request))
    # Set as a header, not media_type: Starlette would append a second charset to it.
    return Response(body, headers={"Content-Type": CONTENT_TYPE_LATEST})


async def _usage_lag_s(request: Request) -> float | None:
    """The usage pipeline's lag; None when usage is off or Redis doesn't answer. Every
    other metric is still reported then: that is when they are needed."""
    settings: Settings = request.app.state.settings
    if not settings.usage.enabled:
        return None
    try:
        async with asyncio.timeout(LAG_TIMEOUT_S):
            return await pipeline_lag_s(
                request.app.state.redis,
                stream=settings.usage.stream,
                group=settings.usage.worker.group,
            )
    except (RedisError, OSError, TimeoutError) as exc:
        log.warning("usage_lag_unavailable", error_type=type(exc).__name__)
        return None
