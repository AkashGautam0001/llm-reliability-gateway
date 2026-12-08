"""Fault injection: make the mock slow or failing, on purpose and on demand.

Faults come from two places, the per-request one winning:
1. defaults stored on the app, set with ``PUT /_mock/faults``;
2. ``X-Mock-*`` request headers, which override single fields for one request.
"""

import random
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

Sleep = Callable[[float], Awaitable[None]]


class FaultKind(StrEnum):
    """A fault the mock injected. Reported in the ``X-Mock-Fault`` response header, so a
    test can tell a failure we caused on purpose from a real bug."""

    LATENCY = "latency"
    ERROR = "error"


class FaultConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    latency_ms: int = Field(default=0, ge=0, le=600_000)
    jitter_ms: int = Field(default=0, ge=0, le=600_000)
    error_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    error_status: int = Field(default=500, ge=400, le=599)


# Header name -> FaultConfig field. Header names are compared lowercase.
FAULT_HEADERS: Mapping[str, str] = {
    "x-mock-latency-ms": "latency_ms",
    "x-mock-jitter-ms": "jitter_ms",
    "x-mock-error-rate": "error_rate",
    "x-mock-status": "error_status",
}


class InvalidFaultHeaderError(ValueError):
    pass


def config_for_request(defaults: FaultConfig, headers: Mapping[str, str]) -> FaultConfig:
    """Apply the request's ``X-Mock-*`` headers on top of the defaults.

    ``X-Mock-Status`` alone means "always fail with this status": without an explicit
    ``X-Mock-Error-Rate`` it sets the rate to 1.
    """
    overrides: dict[str, Any] = {
        field_name: headers[header]
        for header, field_name in FAULT_HEADERS.items()
        if header in headers
    }
    if "error_status" in overrides and "error_rate" not in overrides:
        overrides["error_rate"] = 1.0
    if not overrides:
        return defaults
    try:
        return FaultConfig.model_validate(defaults.model_dump() | overrides)
    except ValidationError as exc:
        names = {v: k for k, v in FAULT_HEADERS.items()}
        problems = "; ".join(
            f"{names.get(str(error['loc'][0]), error['loc'][0])}: {error['msg']}"
            for error in exc.errors()
        )
        raise InvalidFaultHeaderError(problems) from exc


@dataclass(frozen=True)
class FaultPlan:
    """What will happen to one request, decided up front."""

    delay_s: float = 0.0
    error_status: int | None = None
    kinds: tuple[FaultKind, ...] = field(default=())


def plan_faults(config: FaultConfig, rng: random.Random) -> FaultPlan:
    kinds: list[FaultKind] = []

    delay_ms = config.latency_ms + (rng.uniform(0, config.jitter_ms) if config.jitter_ms else 0)
    if delay_ms > 0:
        kinds.append(FaultKind.LATENCY)

    # random() is in [0, 1): a rate of 0 never fires and a rate of 1 always does.
    error_status = None
    if config.error_rate > 0 and rng.random() < config.error_rate:
        error_status = config.error_status
        kinds.append(FaultKind.ERROR)

    return FaultPlan(delay_s=delay_ms / 1000, error_status=error_status, kinds=tuple(kinds))


def openai_error_body(status: int, message: str) -> dict[str, Any]:
    """An error body shaped like OpenAI's, with the ``type`` a real provider would use."""
    if status == 401:
        error_type = "authentication_error"
    elif status == 403:
        error_type = "permission_error"
    elif status == 429:
        error_type = "rate_limit_error"
    elif status >= 500:
        error_type = "server_error"
    else:
        error_type = "invalid_request_error"
    return {"error": {"message": message, "type": error_type, "param": None, "code": None}}
