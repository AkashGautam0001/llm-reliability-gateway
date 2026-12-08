"""The mock provider's HTTP app.

Run it with ``uv run uvicorn mock_provider.app:app --port 9000``.
"""

import time
from collections.abc import Callable

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from mock_provider.completions import complete
from mock_provider.schemas import ChatCompletion, ChatCompletionRequest

Clock = Callable[[], float]


async def _invalid_request(_: Request, exc: RequestValidationError) -> JSONResponse:
    """Answer in OpenAI's error shape, so the gateway's adapter sees what a real provider sends."""
    problems = "; ".join(
        f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}" for error in exc.errors()
    )
    return JSONResponse(
        status_code=400,
        content={
            "error": {
                "message": f"Invalid request: {problems}",
                "type": "invalid_request_error",
                "param": None,
                "code": None,
            }
        },
    )


def create_app(clock: Clock = time.time) -> FastAPI:
    """``clock`` is injectable so tests can pin the ``created`` timestamp."""
    app = FastAPI(title="Mock LLM provider", docs_url=None, redoc_url=None)
    app.exception_handler(RequestValidationError)(_invalid_request)

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/v1/chat/completions")
    async def chat_completions(request: ChatCompletionRequest) -> ChatCompletion:
        return complete(request, created=int(clock()))

    return app


app = create_app()
