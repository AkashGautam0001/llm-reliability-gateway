"""``POST /v1/chat/completions``: the OpenAI-compatible chat endpoint."""

import time

from fastapi import APIRouter, Request
from fastapi.responses import Response, StreamingResponse

from gateway.api.convert import to_chat_completion, to_domain
from gateway.api.dependencies import DeadlineDep, ProvidersDep, RequestContextDep, RouterDep
from gateway.api.limits import LimitedChatRequest
from gateway.api.streaming import (
    CLIENT_CLOSED_REQUEST,
    MEDIA_TYPE,
    STREAM_HEADERS,
    ClientDisconnectedError,
    first_chunk,
    sse_body,
)
from gateway.core.ids import new_completion_id
from gateway.domain import UsageMeter
from gateway.schemas.chat import ChatCompletion

router = APIRouter(tags=["chat"])


@router.post(
    "/v1/chat/completions",
    # A JSON ChatCompletion, or with stream=true an SSE stream of chunks. A returned
    # Response (the stream) is sent as it is; the model applies to the JSON answer.
    response_model=ChatCompletion,
    responses={200: {"content": {MEDIA_TYPE: {}}}},
)
async def create_chat_completion(
    http_request: Request,
    body: LimitedChatRequest,
    routes: RouterDep,
    providers: ProvidersDep,
    context: RequestContextDep,
    deadline: DeadlineDep,
) -> ChatCompletion | Response:
    """Create a chat completion.

    By the time this runs, FastAPI has validated the body against the schema and the
    limits dependency has checked its size. The router turns the alias in ``model`` into
    ordered candidates. A ``ProviderError`` raised here is turned into the client's error
    by its handler.

    With ``stream=true`` the answer is an SSE stream (see ``gateway.api.streaming``). The
    provider's first chunk is awaited here, so a failure before it is still an ordinary
    error response; a failure after it becomes an error event in the stream. A client
    that leaves during that wait cancels the upstream call; after it, the server notices
    and cancels the stream (see ``sse_body``).

    ``deadline`` (from ``X-Request-Deadline``) is fixed here, before any upstream call,
    and also stored on ``context``. Timeouts (T37) and the attempt executor (T40) take
    their time from it, so no attempt or fallback outlives the request.
    """
    request = to_domain(body)
    # Only the first candidate for now: retrying and falling back through the rest of the
    # list is the executor's job (Days 5-6).
    candidate = routes.candidates(request.model, request, streaming=body.stream)[0]
    provider = providers[candidate.provider]
    # Recorded before the call, so a failed attempt still shows in the headers.
    context.record_attempt(candidate.provider, candidate.model)
    completion_id, created = new_completion_id(), int(time.time())
    if not body.stream:
        result = await provider.complete(request, model=candidate.model)
        context.record_usage(result.usage, estimated=False)
        return to_chat_completion(result, id=completion_id, created=created)

    chunks = provider.stream(request, model=candidate.model)
    # Before answering: a failure here is still an ordinary error response.
    try:
        first = await first_chunk(chunks, http_request.receive)
    except ClientDisconnectedError:
        return Response(status_code=CLIENT_CLOSED_REQUEST)  # for the log: nobody reads it
    include_usage = body.stream_options is not None and body.stream_options.include_usage
    return StreamingResponse(
        sse_body(
            first,
            chunks,
            id=completion_id,
            created=created,
            model=candidate.model,
            include_usage=include_usage,
            meter=UsageMeter.for_request(request),
        ),
        media_type=MEDIA_TYPE,
        headers=STREAM_HEADERS,
    )
