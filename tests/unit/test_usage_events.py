"""``UsageEvent``: built from a request's context, and its trip through a stream entry."""

import uuid
from datetime import UTC, datetime
from decimal import Decimal

import pytest

from gateway.core.context import RequestContext
from gateway.domain import Usage
from gateway.usage import UsageEvent
from tests.conftest import TEST_PRINCIPAL

EVENT = UsageEvent(
    id=uuid.UUID(int=7),
    request_id="req-1",
    created_at=datetime(2026, 12, 18, 23, 59, 59, 123456, tzinfo=UTC),
    tenant_id=uuid.UUID(int=1),
    key_id=uuid.UUID(int=2),
    alias="fast",
    provider="mock",
    model="mock-small",
    stream=True,
    status=200,
    error_code=None,
    cache_status="MISS",
    input_tokens=12,
    output_tokens=34,
    cached_input_tokens=5,
    usage_estimated=False,
    cost_usd=Decimal("0.000000123"),
    attempts=2,
    fallback_used=True,
    latency_ms=1500,
    ttft_ms=None,
)


def as_redis_returns(fields: dict[str, str]) -> dict[bytes, bytes]:
    return {k.encode(): v.encode() for k, v in fields.items()}


def test_an_event_survives_the_trip_through_a_stream_entry() -> None:
    assert UsageEvent.from_fields(as_redis_returns(EVENT.to_fields())) == EVENT
    assert UsageEvent.from_fields(EVENT.to_fields()) == EVENT  # decode_responses=True


def test_an_entry_is_flat_strings_without_the_nones() -> None:
    fields = EVENT.to_fields()

    assert all(isinstance(value, str) for value in fields.values())
    assert "error_code" not in fields
    assert "ttft_ms" not in fields
    assert fields["v"] == "1"
    assert (fields["stream"], fields["usage_estimated"]) == ("1", "0")
    assert fields["cost_usd"] == "1.23E-7"  # Decimal's own text: exact, whatever its form
    assert Decimal(fields["cost_usd"]) == EVENT.cost_usd


def test_an_entry_of_another_version_is_refused() -> None:
    fields = EVENT.to_fields() | {"v": "2"}

    with pytest.raises(ValueError, match="version"):
        UsageEvent.from_fields(fields)


def test_an_entry_missing_a_required_field_is_refused() -> None:
    fields = EVENT.to_fields()
    del fields["tenant_id"]

    with pytest.raises(ValueError, match="tenant_id"):
        UsageEvent.from_fields(fields)


def test_events_are_immutable() -> None:
    with pytest.raises(AttributeError):
        EVENT.status = 500  # type: ignore[misc]


def named(context: RequestContext, *, stream: bool = False) -> RequestContext:
    context.record_request(TEST_PRINCIPAL, "fast", stream=stream)
    return context


def test_a_request_that_named_no_model_has_no_event() -> None:
    context = RequestContext(request_id="r")
    context.principal = TEST_PRINCIPAL  # authenticated, but went no further

    assert UsageEvent.from_context(context, status=400) is None


def test_an_answered_request_carries_its_usage_and_cost() -> None:
    context = named(RequestContext(request_id="r"))
    context.record_attempt("mock", "mock-small")
    context.record_usage(Usage(10, 20, cached_input_tokens=4), estimated=False, cost=Decimal("2"))

    event = UsageEvent.from_context(context, status=200)

    assert event is not None
    assert (event.input_tokens, event.output_tokens, event.cached_input_tokens) == (10, 20, 4)
    assert event.cost_usd == Decimal(2)
    assert event.created_at == context.received_at


def test_a_request_that_used_nothing_costs_zero_not_unknown() -> None:
    context = named(RequestContext(request_id="r"))
    context.record_error("upstream_error")

    event = UsageEvent.from_context(context, status=502)

    assert event is not None
    assert (event.cost_usd, event.error_code, event.provider) == (0, "upstream_error", None)


def test_usage_without_a_price_costs_unknown() -> None:
    context = named(RequestContext(request_id="r"))
    context.record_usage(Usage(1, 1), estimated=False, cost=None)

    event = UsageEvent.from_context(context, status=200)

    assert event is not None
    assert event.cost_usd is None


def test_a_client_that_left_mid_stream_is_recorded_as_such() -> None:
    context = named(RequestContext(request_id="r"), stream=True)
    context.record_first_byte()
    context.stream_outcome = "client_disconnected"

    event = UsageEvent.from_context(context, status=200)

    assert event is not None
    assert event.error_code == "client_disconnected"
    assert event.ttft_ms is not None
    assert event.stream


def test_the_first_byte_is_recorded_once() -> None:
    context = RequestContext(request_id="r")
    context.record_first_byte()
    first = context.ttft_ms
    context.started -= 10  # ten seconds later
    context.record_first_byte()

    assert context.ttft_ms == first
