"""The mock provider's HTTP app.

Run it with ``uv run uvicorn mock_provider.app:app --port 9000``.
"""

import asyncio
import os
import random
import time
from collections.abc import Callable

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel

from mock_provider.completions import complete, stream_chunks
from mock_provider.failures import failure_response
from mock_provider.faults import (
    FaultConfig,
    InvalidFaultHeaderError,
    Sleep,
    config_for_request,
    openai_error_body,
    plan_faults,
    recovered,
    stream_pacing,
)
from mock_provider.scenarios import (
    HEALTHY,
    SCENARIOS,
    Scenario,
    UnknownScenarioError,
    get_scenario,
)
from mock_provider.schemas import ChatCompletionRequest
from mock_provider.sse import StreamStats, encode_chunks, sse_stream

Clock = Callable[[], float]
FAULT_HEADER = "X-Mock-Fault"
CUSTOM = "custom"  # the active scenario's name after faults were set by hand


class ScenarioRequest(BaseModel):
    name: str


class ActiveScenario(BaseModel):
    name: str
    faults: FaultConfig


async def _invalid_request(_: Request, exc: RequestValidationError) -> JSONResponse:
    """Answer in OpenAI's error shape, so the gateway's adapter sees what a real provider sends."""
    problems = "; ".join(
        f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}" for error in exc.errors()
    )
    return JSONResponse(
        status_code=400, content=openai_error_body(400, f"Invalid request: {problems}")
    )


def create_app(
    clock: Clock = time.time,
    rng: random.Random | None = None,
    sleep: Sleep = asyncio.sleep,
    monotonic: Clock = time.monotonic,
    scenario: str = HEALTHY,
) -> FastAPI:
    """Everything non-deterministic is injectable: the clocks, the randomness and the
    sleeping. Tests pass a seeded ``Random`` and a sleep that records instead of waiting.

    ``clock`` is wall time, for the ``created`` field. ``monotonic`` measures durations
    (recover_after_s): it never jumps when the system clock is changed.

    ``scenario`` is the one to start in. An unknown name raises right away, so a
    misconfigured mock fails at startup instead of silently running healthy.
    """
    app = FastAPI(title="Mock LLM provider", docs_url=None, redoc_url=None)
    app.exception_handler(RequestValidationError)(_invalid_request)
    start = get_scenario(scenario)
    app.state.fault_defaults = start.faults
    app.state.scenario_name = start.name
    app.state.faults_set_at = monotonic()
    app.state.stream_stats = StreamStats()
    rng = rng or random.Random()

    def current_defaults() -> FaultConfig:
        defaults: FaultConfig = app.state.fault_defaults
        if recovered(defaults, set_at=app.state.faults_set_at, now=monotonic()):
            return FaultConfig()
        return defaults

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/_mock/faults")
    async def get_faults() -> FaultConfig:
        config: FaultConfig = app.state.fault_defaults
        return config

    def apply(name: str, config: FaultConfig) -> None:
        app.state.fault_defaults = config
        app.state.scenario_name = name
        app.state.faults_set_at = monotonic()  # restarts recover_after_s

    def active() -> ActiveScenario:
        return ActiveScenario(name=app.state.scenario_name, faults=app.state.fault_defaults)

    @app.put("/_mock/faults")
    async def set_faults(config: FaultConfig) -> FaultConfig:
        apply(CUSTOM, config)
        return config

    @app.delete("/_mock/faults")
    async def reset_faults() -> FaultConfig:
        apply(HEALTHY, FaultConfig())
        config: FaultConfig = app.state.fault_defaults
        return config

    @app.get("/_mock/scenarios")
    async def list_scenarios() -> list[Scenario]:
        return list(SCENARIOS.values())

    @app.get("/_mock/scenario")
    async def get_active_scenario() -> ActiveScenario:
        return active()

    @app.post("/_mock/scenario", response_model=None)
    async def set_scenario(body: ScenarioRequest) -> ActiveScenario | JSONResponse:
        try:
            chosen = get_scenario(body.name)
        except UnknownScenarioError as exc:
            return JSONResponse(status_code=404, content=openai_error_body(404, str(exc)))
        apply(chosen.name, chosen.faults)
        return active()

    @app.delete("/_mock/scenario")
    async def reset_scenario() -> ActiveScenario:
        apply(HEALTHY, FaultConfig())
        return active()

    @app.get("/_mock/stats")
    async def get_stats() -> StreamStats:
        stats: StreamStats = app.state.stream_stats
        return stats

    @app.delete("/_mock/stats")
    async def reset_stats() -> StreamStats:
        app.state.stream_stats = StreamStats()
        stats: StreamStats = app.state.stream_stats
        return stats

    # response_model=None: the route returns either a JSON body or a stream, so FastAPI
    # must not try to build one response schema from the union.
    @app.post("/v1/chat/completions", response_model=None)
    async def chat_completions(request: ChatCompletionRequest, http_request: Request) -> Response:
        app.state.stream_stats.requests += 1
        try:
            config = config_for_request(current_defaults(), http_request.headers)
        except InvalidFaultHeaderError as exc:
            return JSONResponse(
                status_code=400, content=openai_error_body(400, f"Invalid fault header: {exc}")
            )
        plan = plan_faults(config, rng)
        pacing = stream_pacing(config)
        kinds = plan.kinds + (pacing.kinds() if request.stream else ())
        fault_headers = {FAULT_HEADER: ",".join(kinds)} if kinds else {}

        if plan.delay_s:
            await sleep(plan.delay_s)  # asyncio.sleep: other requests keep being served
        failure = await failure_response(plan, http_request, fault_headers)
        if failure is not None:
            return failure

        created = int(clock())
        if not request.stream:
            return JSONResponse(
                complete(request, created=created).model_dump(), headers=fault_headers
            )
        events = encode_chunks(
            stream_chunks(request, created=created), with_usage=request.wants_stream_usage()
        )
        return StreamingResponse(
            sse_stream(events, pacing=pacing, sleep=sleep, stats=app.state.stream_stats),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", **fault_headers},
        )

    return app


# MOCK_SCENARIO picks the starting scenario, e.g. in Docker Compose.
app = create_app(scenario=os.environ.get("MOCK_SCENARIO", HEALTHY))
