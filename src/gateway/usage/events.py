"""One chat request's usage and outcome, as the gateway publishes it.

A ``UsageEvent`` is built once per request, when the response is finished, from what the
request context recorded along the way. It travels as a Redis stream entry: a flat map
of strings, since that is all a stream holds. ``to_fields`` and ``from_fields`` are the
two ends of that trip, and the only place the wire format is defined.
"""

import uuid
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from decimal import Decimal
from typing import Final, Self

from gateway.core.context import RequestContext

# Bumped on an incompatible change to the fields, so a worker can tell old entries from
# new ones still in the stream during a deploy.
SCHEMA_VERSION: Final = "1"
_VERSION_FIELD: Final = "v"

_INTS: Final = frozenset(
    {"status", "input_tokens", "output_tokens", "cached_input_tokens", "attempts", "latency_ms"}
)
_BOOLS: Final = frozenset({"stream", "usage_estimated", "fallback_used"})
_UUIDS: Final = frozenset({"id", "tenant_id", "key_id"})
# The fields that may be None, so absent from an entry. Every other one must be there.
_OPTIONAL: Final = frozenset(
    {"provider", "model", "error_code", "cache_status", "cost_usd", "ttft_ms"}
)


@dataclass(frozen=True, slots=True)
class UsageEvent:
    """What one request used and how it ended. Mirrors the ``usage_events`` table.

    ``id`` is new for every event and is what the writer deduplicates on: the stream is
    read at least once, so the same event may be written twice. ``request_id`` comes
    from the client when it sent one, and may repeat across requests.
    """

    id: uuid.UUID
    request_id: str
    created_at: datetime  # when the request arrived, UTC
    tenant_id: uuid.UUID
    key_id: uuid.UUID
    alias: str
    provider: str | None
    model: str | None
    stream: bool
    status: int
    error_code: str | None
    cache_status: str | None
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int
    usage_estimated: bool
    # None only when there was usage but no price for the model that served it. A
    # request that used nothing (an error, a cache hit, a replay) costs 0.
    cost_usd: Decimal | None
    attempts: int
    fallback_used: bool
    latency_ms: int
    ttft_ms: int | None

    @classmethod
    def from_context(cls, context: RequestContext, *, status: int) -> Self | None:
        """The event for a finished request; None if it has none to record (it never
        got as far as naming a model the caller may use)."""
        principal, alias = context.principal, context.alias
        if principal is None or alias is None:
            return None
        usage = context.usage
        error_code = context.error_code
        if error_code is None and context.stream_outcome == "client_disconnected":
            error_code = "client_disconnected"
        return cls(
            id=uuid.uuid4(),
            request_id=context.request_id,
            created_at=context.received_at,
            tenant_id=principal.tenant_id,
            key_id=principal.key_id,
            alias=alias,
            provider=context.provider,
            model=context.model,
            stream=context.stream,
            status=status,
            error_code=error_code,
            cache_status=context.cache,
            input_tokens=0 if usage is None else usage.input_tokens,
            output_tokens=0 if usage is None else usage.output_tokens,
            cached_input_tokens=0 if usage is None else usage.cached_input_tokens,
            usage_estimated=usage is not None and context.usage_estimated,
            cost_usd=Decimal(0) if usage is None else context.cost_usd,
            attempts=context.attempts,
            fallback_used=context.fallback_used,
            latency_ms=round(context.elapsed_ms()),
            ttft_ms=None if context.ttft_ms is None else round(context.ttft_ms),
        )

    def to_fields(self) -> dict[str, str]:
        """The stream entry. A None is left out: a stream can't hold one."""
        entry = {_VERSION_FIELD: SCHEMA_VERSION}
        for name, value in asdict(self).items():
            if value is None:
                continue
            if isinstance(value, bool):  # before int: a bool is an int
                entry[name] = "1" if value else "0"
            elif isinstance(value, datetime):
                entry[name] = value.isoformat()
            else:  # str, int, UUID, Decimal: str() round-trips each exactly
                entry[name] = str(value)
        return entry

    @classmethod
    def from_fields(cls, entry: dict[bytes, bytes] | dict[str, str]) -> Self:
        """An event back from its stream entry, as redis-py returns it (bytes or str).

        Raises ``ValueError`` for an entry that isn't one.
        """
        raw = {_text(k): _text(v) for k, v in entry.items()}
        version = raw.pop(_VERSION_FIELD, None)
        if version != SCHEMA_VERSION:
            msg = f"unsupported usage event version: {version!r}"
            raise ValueError(msg)
        values: dict[str, object] = {}
        for f in fields(cls):
            text = raw.get(f.name)
            if text is None:
                if f.name not in _OPTIONAL:
                    msg = f"usage event without {f.name!r}"
                    raise ValueError(msg)
                values[f.name] = None
            elif f.name in _BOOLS:
                values[f.name] = text == "1"
            elif f.name in _INTS or f.name == "ttft_ms":
                values[f.name] = int(text)
            elif f.name in _UUIDS:
                values[f.name] = uuid.UUID(text)
            elif f.name == "created_at":
                values[f.name] = datetime.fromisoformat(text)
            elif f.name == "cost_usd":
                values[f.name] = Decimal(text)
            else:
                values[f.name] = text
        return cls(**values)  # type: ignore[arg-type]


def _text(value: bytes | str) -> str:
    return value.decode() if isinstance(value, bytes) else value
