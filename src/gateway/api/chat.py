"""``POST /v1/chat/completions``: the OpenAI-compatible chat endpoint."""

import time

from fastapi import APIRouter, Depends, Request
from fastapi.responses import Response, StreamingResponse

from gateway.api.convert import to_chat_completion, to_domain
from gateway.api.dependencies import (
    DeadlineDep,
    ExecutorDep,
    PrincipalDep,
    RequestContextDep,
    RouterDep,
)
from gateway.api.limits import LimitedChatRequest
from gateway.api.rate_limit import enforce_rate_limit, reserve_tokens, settle_tokens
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
    # After authentication (router-level), before the body is acted on.
    dependencies=[Depends(enforce_rate_limit)],
)
async def create_chat_completion(
    http_request: Request,
    body: LimitedChatRequest,
    principal: PrincipalDep,
    routes: RouterDep,
    executor: ExecutorDep,
    context: RequestContextDep,
    deadline: DeadlineDep,
) -> ChatCompletion | Response:
    """Create a chat completion.

    By the time this runs, FastAPI has validated the body against the schema and the
    limits dependency has checked its size. The router turns the alias in ``model`` into
    ordered candidates, and the executor works through them: retrying, falling back,
    each attempt under its timeouts and all of them under ``deadline`` (from
    ``X-Request-Deadline``). A ``ProviderError`` that ends the loop is turned into the
    client's error by its handler.

    With ``stream=true`` the answer is an SSE stream (see ``gateway.api.streaming``). The
    first chunk is awaited here, across every retry and fallback, so a failure before it
    is still an ordinary error response; a failure after it becomes an error event in the
    stream, with no fallback. A client that leaves during that wait cancels the upstream
    call; after it, the server notices and cancels the stream (see ``sse_body``).

    Tokens per minute are reserved once the candidates are known and settled however the
    call ends: to the provider's count, to the stream's estimate, or to zero on failure.
    """
    principal.scopes.require_alias(body.model)
    request = to_domain(body)
    candidates = routes.candidates(request.model, request, streaming=body.stream)
    # Tokens per minute: reserved on an estimate now, settled to the real count after.
    reservation = await reserve_tokens(http_request, principal, request)
    completion_id, created = new_completion_id(), int(time.time())
    if not body.stream:
        try:
            result = await executor.complete(request, candidates, deadline)
        except BaseException:
            await settle_tokens(reservation, 0)  # no answer: nothing was used
            raise
        await settle_tokens(reservation, result.usage.total_tokens)
        context.record_usage(result.usage, estimated=False)
        return to_chat_completion(result, id=completion_id, created=created)

    chunks = executor.stream(request, candidates, deadline)
    # Before answering: a failure here is still an ordinary error response.
    try:
        first = await first_chunk(chunks, http_request.receive)
    except ClientDisconnectedError:
        await settle_tokens(reservation, 0)
        return Response(status_code=CLIENT_CLOSED_REQUEST)  # for the log: nobody reads it
    except BaseException:
        await settle_tokens(reservation, 0)
        raise
    served_by = executor.served_by
    include_usage = body.stream_options is not None and body.stream_options.include_usage
    return StreamingResponse(
        sse_body(
            first,
            chunks,
            id=completion_id,
            created=created,
            # The candidate that answered; the first one if the stream was empty.
            model=(served_by or candidates[0]).model,
            include_usage=include_usage,
            meter=UsageMeter.for_request(request),
            reservation=reservation,
        ),
        media_type=MEDIA_TYPE,
        headers=STREAM_HEADERS,
    )
