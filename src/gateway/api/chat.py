"""``POST /v1/chat/completions``: the OpenAI-compatible chat endpoint."""

import time

from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from gateway.api.convert import to_chat_completion, to_domain
from gateway.api.dependencies import ProvidersDep, RequestContextDep, RouterDep
from gateway.api.limits import LimitedChatRequest
from gateway.api.streaming import MEDIA_TYPE, STREAM_HEADERS, first_chunk, sse_body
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
    body: LimitedChatRequest,
    routes: RouterDep,
    providers: ProvidersDep,
    context: RequestContextDep,
) -> ChatCompletion | StreamingResponse:
    """Create a chat completion.

    By the time this runs, FastAPI has validated the body against the schema and the
    limits dependency has checked its size. The router turns the alias in ``model`` into
    ordered candidates. A ``ProviderError`` raised here is turned into the client's error
    by its handler.

    With ``stream=true`` the answer is an SSE stream (see ``gateway.api.streaming``). The
    provider's first chunk is awaited here, so a failure before it is still an ordinary
    error response; a failure after it becomes an error event in the stream.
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
    first = await first_chunk(chunks)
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
