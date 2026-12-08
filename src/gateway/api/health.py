"""Liveness endpoint: answers whether the process is up, nothing more."""

from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel

router = APIRouter(tags=["health"])


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"


@router.get("/healthz")
async def healthz() -> HealthResponse:
    """Return 200 while the process can serve requests.

    It deliberately checks no dependencies: a liveness probe that fails when Redis
    is down would make the orchestrator restart healthy gateways for nothing.
    """
    return HealthResponse()
