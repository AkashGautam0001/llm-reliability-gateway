"""``POST /v1/chat/completions``: the OpenAI-compatible chat endpoint."""

import time

from fastapi import APIRouter

from gateway.api.convert import to_chat_completion, to_domain
from gateway.api.dependencies import ProviderDep, RequestContextDep
from gateway.api.limits import LimitedChatRequest
from gateway.core.errors import InvalidRequestError
from gateway.core.ids import new_completion_id
from gateway.schemas.chat import ChatCompletion

router = APIRouter(tags=["chat"])

# Every alias goes to this mock model until the router resolves aliases (T24).
MOCK_MODEL = "mock-small"


@router.post("/v1/chat/completions")
async def create_chat_completion(
    body: LimitedChatRequest, provider: ProviderDep, context: RequestContextDep
) -> ChatCompletion:
    """Create a chat completion.

    By the time this runs, FastAPI has validated the body against the schema, the limits
    dependency has checked its size, and the provider dependency has picked an adapter.
    A ``ProviderError`` raised here is turned into the client's error by its handler.
    """
    if body.stream:
        raise InvalidRequestError("Streaming (stream=true) is not supported yet.")

    # Recorded before the call, so a failed attempt still shows in the headers.
    context.record_attempt(provider.name, MOCK_MODEL)
    result = await provider.complete(to_domain(body), model=MOCK_MODEL)
    return to_chat_completion(result, id=new_completion_id(), created=int(time.time()))
