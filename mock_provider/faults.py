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
    MALFORMED = "malformed"
    RESET = "reset"
    HANG = "hang"
    SLOW_TTFT = "slow_ttft"
    CHUNK_DELAY = "chunk_delay"
    STREAM_CUT = "stream_cut"


class FailureMode(StrEnum):
    """*How* a request fails when the error rate fires. Each one reaches an HTTP client
    as a different kind of problem."""

    STATUS = "status"  # a clean error response: the client gets a status code
    MALFORMED = "malformed"  # 200 with a body that isn't valid JSON: a parse error
    RESET = "reset"  # the connection drops mid-response: a protocol/transport error
    HANG = "hang"  # no response at all, ever: only a client timeout ends it


class FaultConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    latency_ms: int = Field(default=0, ge=0, le=600_000)
    jitter_ms: int = Field(default=0, ge=0, le=600_000)
    error_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    failure: FailureMode = FailureMode.STATUS
    error_status: int = Field(default=500, ge=400, le=599)
    retry_after_s: int | None = Field(default=None, ge=0, le=86_400)
    # Streaming only. The response starts right away; then the first chunk waits
    # ttft_ms, each later chunk waits chunk_delay_ms, and the connection drops after
    # cut_after_chunks events (0 = right after the headers).
    ttft_ms: int = Field(default=0, ge=0, le=600_000)
    chunk_delay_ms: int = Field(default=0, ge=0, le=600_000)
    cut_after_chunks: int | None = Field(default=None, ge=0)
    # Only for defaults set with PUT /_mock/faults: the faults switch off this many
    # seconds after being set, like a provider recovering from an outage.
    recover_after_s: float | None = Field(default=None, gt=0)


# Header name -> FaultConfig field. Header names are compared lowercase.
# recover_after_s has no header: it needs a start time, which only the admin call sets.
FAULT_HEADERS: Mapping[str, str] = {
    "x-mock-latency-ms": "latency_ms",
    "x-mock-jitter-ms": "jitter_ms",
    "x-mock-error-rate": "error_rate",
    "x-mock-failure": "failure",
    "x-mock-status": "error_status",
    "x-mock-retry-after": "retry_after_s",
    "x-mock-ttft-ms": "ttft_ms",
    "x-mock-chunk-delay-ms": "chunk_delay_ms",
    "x-mock-cut-after-chunks": "cut_after_chunks",
}

# Naming how to fail implies failing: without an explicit rate, these mean "always".
_IMPLY_ALWAYS = ("error_status", "failure")


class InvalidFaultHeaderError(ValueError):
    pass


def config_for_request(defaults: FaultConfig, headers: Mapping[str, str]) -> FaultConfig:
    """Apply the request's ``X-Mock-*`` headers on top of the defaults.

    ``X-Mock-Status`` or ``X-Mock-Failure`` without ``X-Mock-Error-Rate`` means "always
    fail like this": the rate becomes 1.
    """
    overrides: dict[str, Any] = {
        field_name: headers[header]
        for header, field_name in FAULT_HEADERS.items()
        if header in headers
    }
    if "error_rate" not in overrides and any(name in overrides for name in _IMPLY_ALWAYS):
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


def recovered(config: FaultConfig, *, set_at: float, now: float) -> bool:
    """True once ``recover_after_s`` has passed since the faults were set."""
    return config.recover_after_s is not None and now - set_at >= config.recover_after_s


_FAILURE_KIND = {
    FailureMode.STATUS: FaultKind.ERROR,
    FailureMode.MALFORMED: FaultKind.MALFORMED,
    FailureMode.RESET: FaultKind.RESET,
    FailureMode.HANG: FaultKind.HANG,
}


@dataclass(frozen=True)
class StreamPacing:
    """How a stream misbehaves once it has started."""

    ttft_s: float = 0.0
    chunk_delay_s: float = 0.0
    cut_after: int | None = None

    def kinds(self) -> tuple[FaultKind, ...]:
        found = []
        if self.ttft_s:
            found.append(FaultKind.SLOW_TTFT)
        if self.chunk_delay_s:
            found.append(FaultKind.CHUNK_DELAY)
        if self.cut_after is not None:
            found.append(FaultKind.STREAM_CUT)
        return tuple(found)


def stream_pacing(config: FaultConfig) -> StreamPacing:
    return StreamPacing(
        ttft_s=config.ttft_ms / 1000,
        chunk_delay_s=config.chunk_delay_ms / 1000,
        cut_after=config.cut_after_chunks,
    )


@dataclass(frozen=True)
class FaultPlan:
    """What will happen to one request, decided up front."""

    delay_s: float = 0.0
    failure: FailureMode | None = None
    error_status: int = 500
    retry_after_s: int | None = None
    kinds: tuple[FaultKind, ...] = field(default=())


def plan_faults(config: FaultConfig, rng: random.Random) -> FaultPlan:
    kinds: list[FaultKind] = []

    delay_ms = config.latency_ms + (rng.uniform(0, config.jitter_ms) if config.jitter_ms else 0)
    if delay_ms > 0:
        kinds.append(FaultKind.LATENCY)

    # random() is in [0, 1): a rate of 0 never fires and a rate of 1 always does.
    failure = None
    if config.error_rate > 0 and rng.random() < config.error_rate:
        failure = config.failure
        kinds.append(_FAILURE_KIND[failure])

    return FaultPlan(
        delay_s=delay_ms / 1000,
        failure=failure,
        error_status=config.error_status,
        retry_after_s=config.retry_after_s,
        kinds=tuple(kinds),
    )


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
