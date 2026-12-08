"""The mock provider's HTTP app.

Run it with ``uv run uvicorn mock_provider.app:app --port 9000``.
"""

import time
from collections.abc import Callable

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse

from mock_provider.completions import complete, stream_chunks
from mock_provider.schemas import ChatCompletion, ChatCompletionRequest
from mock_provider.sse import sse_stream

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

    # response_model=None: the route returns either a JSON body or a stream, so FastAPI
    # must not try to build one response schema from the union.
    @app.post("/v1/chat/completions", response_model=None)
    async def chat_completions(
        request: ChatCompletionRequest,
    ) -> ChatCompletion | StreamingResponse:
        created = int(clock())
        if not request.stream:
            return complete(request, created=created)
        return StreamingResponse(
            sse_stream(
                stream_chunks(request, created=created),
                with_usage=request.wants_stream_usage(),
            ),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache"},
        )

    return app


app = create_app()
