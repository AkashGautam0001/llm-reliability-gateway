"""Spending budgets on the chat endpoint: reserve the worst case before the call, settle
the real cost after it.

``reserve_budget`` runs once the candidates are known (the estimate needs their prices)
and after the rate limits (a throttled request must not hold budget). ``settle_budget``
runs however the call ends: at the cost of what was used, or at zero for a call that
produced nothing.
"""

from collections.abc import Sequence
from datetime import datetime
from decimal import Decimal

import tiktoken
from fastapi import Request
from redis.exceptions import RedisError

from gateway.auth.principal import Principal
from gateway.core.context import current_request_context, get_request_id
from gateway.core.deadline import Deadline
from gateway.core.errors import BudgetExceededError, BudgetUnavailableError, ModelNotPricedError
from gateway.core.logging import get_logger
from gateway.cost import PriceTable, cost_usd
from gateway.domain import ChatRequest, Usage
from gateway.limits import count_prompt_tokens
from gateway.limits.budget import BudgetLedger, BudgetReservation
from gateway.routing.config import Candidate
from gateway.settings import Settings

log = get_logger("gateway.limits")


def worst_case_cost(
    request: ChatRequest,
    candidates: Sequence[Candidate],
    prices: PriceTable,
    *,
    prompt_tokens: int,
    max_output_tokens: int,
    when: datetime,
) -> Decimal:
    """The most the request can cost: every prompt token uncached, the whole
    ``max_output_tokens`` generated, at the dearest candidate (any of them may end up
    serving it, after fallbacks).

    Raises ``ModelNotPricedError`` if a candidate has no price at ``when``: its cost
    can't be bounded, so a request held to a budget may not use it.
    """
    usage = Usage(input_tokens=prompt_tokens, output_tokens=max_output_tokens)
    worst = Decimal(0)
    for candidate in candidates:
        price = prices.price_at(candidate.provider, candidate.model, when)
        if price is None:
            raise ModelNotPricedError(
                f"This API key has a spending budget, and the model {request.model!r} "
                "can be served by a model with no price, so its cost can't be capped."
            )
        worst = max(worst, cost_usd(usage, price))
    return worst


async def reserve_budget(
    http_request: Request,
    principal: Principal,
    request: ChatRequest,
    candidates: Sequence[Candidate],
    *,
    prices: PriceTable,
    deadline: Deadline,
    requested_at: datetime,
) -> BudgetReservation | None:
    """Reserve the request's worst-case cost against every budget of its caller.

    Returns the reservation to settle, or None: the caller has no budget, or budgets
    are off. Raises ``BudgetExceededError`` (429) if it doesn't fit in one of them, and
    ``BudgetUnavailableError`` (503) if Redis can't be reached: budgets fail closed.
    """
    ledger: BudgetLedger | None = http_request.app.state.budget_ledger
    if ledger is None or not principal.budgets:
        return None
    settings: Settings = http_request.app.state.settings
    encoding: tiktoken.Encoding | None = http_request.app.state.prompt_encoding
    estimate = worst_case_cost(
        request,
        candidates,
        prices,
        prompt_tokens=count_prompt_tokens(request, encoding),
        max_output_tokens=request.max_tokens or settings.limits.max_output_tokens,
        when=requested_at,
    )
    try:
        return await ledger.reserve(
            principal.budgets,
            estimate,
            now=requested_at,
            # The request can't run past its deadline; the margin covers settling after it.
            ttl_s=deadline.remaining() + settings.budgets.reservation_margin_s,
            request_id=get_request_id() or "",
        )
    except BudgetExceededError as exc:
        if (context := current_request_context()) is not None:
            context.over_budget_of = exc.scope
        raise
    except RedisError as exc:
        log.warning("budget_unavailable", error_type=type(exc).__name__)
        raise BudgetUnavailableError from None


async def settle_budget(reservation: BudgetReservation | None, cost: Decimal | None) -> None:
    """Charge what the request cost in place of its reservation. ``None`` (no price for
    the model that answered: not possible for a request that reserved) charges 0."""
    if reservation is not None:
        await reservation.settle(cost if cost is not None else Decimal(0))
