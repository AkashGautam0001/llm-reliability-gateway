"""``POST /v1/chat/completions``: the OpenAI-compatible chat endpoint."""

from datetime import UTC, datetime
from decimal import Decimal

from fastapi import APIRouter, Depends, Request
from fastapi.responses import Response, StreamingResponse

from gateway.api.budgets import reserve_budget, settle_budget
from gateway.api.caching import CacheSlot, cache_slot
from gateway.api.convert import to_chat_completion, to_domain
from gateway.api.dependencies import (
    DeadlineDep,
    ExecutorDep,
    PricesDep,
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
from gateway.cache.store import CachedCompletion, CacheStatus
from gateway.core.context import RequestContext
from gateway.core.ids import new_completion_id
from gateway.cost import Price, PriceTable, cost_or_none
from gateway.domain import UsageMeter
from gateway.limits import TokenReservation
from gateway.limits.budget import BudgetReservation
from gateway.routing.config import Candidate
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
    prices: PricesDep,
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
    Spending budgets the same way, in USD: the worst case is reserved before the call and
    the real cost settled after it.

    The cost is the usage at the price of the candidate that answered, as in force when
    the request arrived: in ``X-Cost-USD`` and ``usage.cost_usd`` for a JSON answer; in
    the final usage chunk (if asked for) and the access log for a stream.

    A non-streamed request the cache may serve (see ``gateway.cache.eligibility``) is
    looked up before anything is reserved. A hit is answered at once, at a cost of 0; a
    miss goes upstream, and its answer is stored once complete.
    """
    principal.scopes.require_alias(body.model)
    request = to_domain(body)
    candidates = routes.candidates(request.model, request, streaming=body.stream)
    slot = None if body.stream else cache_slot(http_request, principal, request, routes, context)
    if slot is not None:
        cached = await _lookup(slot, context)
        if cached is not None:
            return cached
    # Tokens per minute: reserved on an estimate now, settled to the real count after.
    reservation = await reserve_tokens(http_request, principal, request)
    # One moment for the whole request: its `created`, the prices it is charged at and
    # the budget period it counts in.
    requested_at = datetime.now(UTC)
    try:
        # After the rate limits: a throttled request holds no budget.
        budget = await reserve_budget(
            http_request,
            principal,
            request,
            candidates,
            prices=prices,
            deadline=deadline,
            requested_at=requested_at,
        )
    except BaseException:
        await settle_tokens(reservation, 0)
        raise
    completion_id, created = new_completion_id(), int(requested_at.timestamp())
    if not body.stream:
        try:
            result = await executor.complete(request, candidates, deadline)
        except BaseException:
            await _release(reservation, budget)  # no answer: nothing was used
            raise
        await settle_tokens(reservation, result.usage.total_tokens)
        price = _price(prices, executor.served_by or candidates[0], requested_at)
        cost = cost_or_none(result.usage, price)
        await settle_budget(budget, cost)
        context.record_usage(result.usage, estimated=False, cost=cost)
        if slot is not None:
            served = executor.served_by or candidates[0]
            await slot.put(CachedCompletion(provider=served.provider, result=result))
        return to_chat_completion(result, id=completion_id, created=created, cost=cost)

    chunks = executor.stream(request, candidates, deadline)
    # Before answering: a failure here is still an ordinary error response.
    try:
        first = await first_chunk(chunks, http_request.receive)
    except ClientDisconnectedError:
        await _release(reservation, budget)
        return Response(status_code=CLIENT_CLOSED_REQUEST)  # for the log: nobody reads it
    except BaseException:
        await _release(reservation, budget)
        raise
    # The candidate that answered; the first one if the stream was empty.
    served_by = executor.served_by or candidates[0]
    include_usage = body.stream_options is not None and body.stream_options.include_usage
    return StreamingResponse(
        sse_body(
            first,
            chunks,
            id=completion_id,
            created=created,
            model=served_by.model,
            include_usage=include_usage,
            meter=UsageMeter.for_request(request),
            reservation=reservation,
            budget=budget,
            price=_price(prices, served_by, requested_at),
        ),
        media_type=MEDIA_TYPE,
        headers=STREAM_HEADERS,
    )


async def _lookup(slot: CacheSlot, context: RequestContext) -> ChatCompletion | None:
    """The cached answer, as a new completion costing 0; None on a miss."""
    entry = await slot.get()
    if entry is None:
        context.record_cache(CacheStatus.MISS)
        return None
    context.record_cache(CacheStatus.HIT)
    free = Decimal(0)  # nothing was called upstream
    context.record_usage(entry.result.usage, estimated=False, cost=free)
    created = int(datetime.now(UTC).timestamp())
    return to_chat_completion(entry.result, id=new_completion_id(), created=created, cost=free)


async def _release(tokens: TokenReservation | None, budget: BudgetReservation | None) -> None:
    """Give back everything reserved: the call ended without producing anything."""
    try:
        await settle_tokens(tokens, 0)
    finally:
        await settle_budget(budget, None)


def _price(prices: PriceTable, candidate: Candidate, when: datetime) -> Price | None:
    """The candidate's price at ``when``; None if it has none (the cost is then unknown)."""
    return prices.price_at(candidate.provider, candidate.model, when)
