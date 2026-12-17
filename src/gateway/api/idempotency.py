"""``Idempotency-Key`` on the chat endpoint: a retried request gets the first one's answer.

A client that times out can't tell whether its request ran. Retrying it blindly risks
paying twice, the same problem as a payment charged twice. With the same
``Idempotency-Key`` on both, the gateway runs it once:

* the first request claims the key and runs; its answer is kept for ``ttl_s`` (24 h);
* a retry after it finished gets that same answer back, byte for byte, with
  ``Idempotent-Replayed: true``. Nothing runs and nothing is charged;
* a retry while it is still running gets 409 ``idempotency_in_progress`` (retryable);
* the same key with a different body gets 422 ``idempotency_key_reused``.

A request that fails gives the key back, so a retry runs anew: most failures (a 503, a
429, an upstream error) are worth retrying, and nothing was charged for them. A claim
outlives its request only by ``claim_margin_s`` past the deadline, so a gateway that
crashes mid-request locks its key for minutes, not a day.

Keys are per tenant (``idem:{tenant}:{key}``): two tenants can't collide or see each
other's answers. Streamed requests are refused with a key: a stream already half sent
can't be replayed as the same bytes. If Redis is down, requests with a key get 503
``idempotency_unavailable`` (fail closed); requests without one never touch it.
"""

import asyncio
import hashlib
import re
from dataclasses import dataclass
from decimal import Decimal
from typing import Final

from fastapi import Request
from fastapi.responses import Response
from redis.exceptions import RedisError

from gateway.auth.principal import Principal
from gateway.cache import canonical_json
from gateway.core.context import RequestContext, get_request_id
from gateway.core.deadline import Deadline
from gateway.core.errors import (
    IdempotencyInProgressError,
    IdempotencyKeyReusedError,
    IdempotencyUnavailableError,
    InvalidIdempotencyKeyError,
)
from gateway.core.logging import get_logger
from gateway.domain import Usage
from gateway.idempotency import IdempotencyRecord, IdempotencyStore, record_key
from gateway.schemas.chat import ChatCompletion, ChatCompletionRequest
from gateway.settings import IdempotencySettings

IDEMPOTENCY_HEADER: Final = "idempotency-key"
REPLAYED_HEADER: Final = "idempotent-replayed"
# Printable ASCII without spaces, as Stripe and the IETF draft allow: UUIDs, ULIDs, and
# anything else a client is likely to generate.
_VALID_KEY: Final = re.compile(r"[\x21-\x7e]{1,255}")
# A retry while the first request runs is told to come back in this long.
_IN_PROGRESS_RETRY_S: Final = 1.0

log = get_logger("gateway.idempotency")


def fingerprint(body: ChatCompletionRequest) -> str:
    """SHA-256 of the request body in canonical form: the same request, however its JSON
    is formatted or ordered, has the same fingerprint."""
    return hashlib.sha256(canonical_json(body.model_dump(mode="json"))).hexdigest()


@dataclass(frozen=True, slots=True)
class IdempotencyClaim:
    """A request's hold on its key, to finish with its answer or give back."""

    store: IdempotencyStore
    key: str
    claim: str  # the in-progress record, exactly as stored
    fingerprint: str
    ttl_ms: int

    async def complete(self, response: ChatCompletion) -> None:
        """Keep ``response`` as the key's answer. If that fails, the answer still goes to
        the client; the claim then expires, and a later retry runs again."""
        record = IdempotencyRecord(
            state="done", fingerprint=self.fingerprint, response=response.model_dump_json()
        )
        try:
            kept = await self.store.finish(
                self.key, self.claim, record.model_dump_json(), ttl_ms=self.ttl_ms
            )
        except RedisError as exc:
            log.warning("idempotency_store_failed", op="complete", error=type(exc).__name__)
            return
        if not kept:
            log.warning("idempotency_claim_lost", op="complete")

    async def release(self) -> None:
        """Give the key back, so a retry runs anew. Shielded: it must happen even when
        the request is being cancelled."""
        try:
            await asyncio.shield(self.store.finish(self.key, self.claim, None, ttl_ms=0))
        except RedisError as exc:
            log.warning("idempotency_store_failed", op="release", error=type(exc).__name__)


async def claim_idempotency_key(
    http_request: Request,
    principal: Principal,
    body: ChatCompletionRequest,
    deadline: Deadline,
    context: RequestContext,
) -> IdempotencyClaim | Response | None:
    """For a request with ``Idempotency-Key``: the claim to finish, or the stored answer
    to return as it is. None for a request without the header.

    Raises ``InvalidIdempotencyKeyError`` (a bad key, or a streamed request),
    ``IdempotencyInProgressError``, ``IdempotencyKeyReusedError`` or
    ``IdempotencyUnavailableError``.
    """
    value = http_request.headers.get(IDEMPOTENCY_HEADER)
    store: IdempotencyStore | None = http_request.app.state.idempotency_store
    if value is None or store is None:
        return None
    if not _VALID_KEY.fullmatch(value):
        raise InvalidIdempotencyKeyError(
            "The Idempotency-Key header must be 1 to 255 printable ASCII characters, "
            "without spaces."
        )
    if body.stream:
        raise InvalidIdempotencyKeyError(
            "Idempotency-Key is supported only for non-streamed requests."
        )
    settings: IdempotencySettings = http_request.app.state.settings.idempotency
    key = record_key(principal.tenant_id, value)
    fp = fingerprint(body)
    claim = IdempotencyRecord(
        state="in_progress", fingerprint=fp, owner=get_request_id()
    ).model_dump_json()
    claim_ms = int((deadline.remaining() + settings.claim_margin_s) * 1000)
    try:
        existing = await store.claim(key, claim, ttl_ms=max(1, claim_ms))
    except RedisError as exc:
        log.warning("idempotency_unavailable", error=type(exc).__name__)
        raise IdempotencyUnavailableError from None
    if existing is None:
        return IdempotencyClaim(store, key, claim, fp, ttl_ms=settings.ttl_s * 1000)
    record = IdempotencyRecord.model_validate_json(existing)
    if record.fingerprint != fp:
        raise IdempotencyKeyReusedError(
            "This idempotency key was already used for a different request. "
            "Use a new key for a new request."
        )
    if record.state == "in_progress" or record.response is None:
        raise IdempotencyInProgressError(retry_after_s=_IN_PROGRESS_RETRY_S)
    return _replay(record.response, context)


def _replay(stored: str, context: RequestContext) -> Response:
    """The stored answer, unchanged. This request ran nothing, so it costs 0."""
    usage = ChatCompletion.model_validate_json(stored).usage
    if usage is not None:
        tokens = Usage(usage.prompt_tokens, usage.completion_tokens)
        context.record_usage(tokens, estimated=False, cost=Decimal(0))
    return Response(stored, media_type="application/json", headers={REPLAYED_HEADER: "true"})
