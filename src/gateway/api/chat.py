"""``POST /v1/chat/completions``: the OpenAI-compatible chat endpoint."""

import time

from fastapi import APIRouter

from gateway.api.convert import to_chat_completion, to_domain
from gateway.api.dependencies import ProvidersDep, RequestContextDep, RouterDep
from gateway.api.limits import LimitedChatRequest
from gateway.core.errors import InvalidRequestError
from gateway.core.ids import new_completion_id
from gateway.schemas.chat import ChatCompletion

router = APIRouter(tags=["chat"])


@router.post("/v1/chat/completions")
async def create_chat_completion(
    body: LimitedChatRequest,
    routes: RouterDep,
    providers: ProvidersDep,
    context: RequestContextDep,
) -> ChatCompletion:
    """Create a chat completion.

    By the time this runs, FastAPI has validated the body against the schema and the
    limits dependency has checked its size. The router turns the alias in ``model`` into
    ordered candidates. A ``ProviderError`` raised here is turned into the client's error
    by its handler.
    """
    if body.stream:
        raise InvalidRequestError("Streaming (stream=true) is not supported yet.")

    request = to_domain(body)
    # Only the first candidate for now: retrying and falling back through the rest of the
    # list is the executor's job (Days 5-6).
    candidate = routes.candidates(request.model, request)[0]
    provider = providers[candidate.provider]
    # Recorded before the call, so a failed attempt still shows in the headers.
    context.record_attempt(candidate.provider, candidate.model)
    result = await provider.complete(request, model=candidate.model)
    return to_chat_completion(result, id=new_completion_id(), created=int(time.time()))
