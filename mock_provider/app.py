"""The mock provider's HTTP app.

Run it with ``uv run uvicorn mock_provider.app:app --port 9000``.
"""

import asyncio
import random
import time
from collections.abc import Callable

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse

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
)
from mock_provider.schemas import ChatCompletionRequest
from mock_provider.sse import sse_stream

Clock = Callable[[], float]
FAULT_HEADER = "X-Mock-Fault"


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
) -> FastAPI:
    """Everything non-deterministic is injectable: the clocks, the randomness and the
    sleeping. Tests pass a seeded ``Random`` and a sleep that records instead of waiting.

    ``clock`` is wall time, for the ``created`` field. ``monotonic`` measures durations
    (recover_after_s): it never jumps when the system clock is changed.
    """
    app = FastAPI(title="Mock LLM provider", docs_url=None, redoc_url=None)
    app.exception_handler(RequestValidationError)(_invalid_request)
    app.state.fault_defaults = FaultConfig()
    app.state.faults_set_at = monotonic()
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

    @app.put("/_mock/faults")
    async def set_faults(config: FaultConfig) -> FaultConfig:
        app.state.fault_defaults = config
        app.state.faults_set_at = monotonic()
        return config

    @app.delete("/_mock/faults")
    async def reset_faults() -> FaultConfig:
        app.state.fault_defaults = FaultConfig()
        config: FaultConfig = app.state.fault_defaults
        return config

    # response_model=None: the route returns either a JSON body or a stream, so FastAPI
    # must not try to build one response schema from the union.
    @app.post("/v1/chat/completions", response_model=None)
    async def chat_completions(request: ChatCompletionRequest, http_request: Request) -> Response:
        try:
            config = config_for_request(current_defaults(), http_request.headers)
        except InvalidFaultHeaderError as exc:
            return JSONResponse(
                status_code=400, content=openai_error_body(400, f"Invalid fault header: {exc}")
            )
        plan = plan_faults(config, rng)
        fault_headers = {FAULT_HEADER: ",".join(plan.kinds)} if plan.kinds else {}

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
        return StreamingResponse(
            sse_stream(
                stream_chunks(request, created=created),
                with_usage=request.wants_stream_usage(),
            ),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", **fault_headers},
        )

    return app


app = create_app()
