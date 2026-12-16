"""The cost of one request: exact arithmetic, fixed precision, and how it is written."""

from datetime import UTC, datetime
from decimal import Decimal

import pytest

from gateway.api.convert import to_chat_completion, to_chat_completion_chunks
from gateway.core.context import RequestContext
from gateway.cost import USD_QUANTUM, Price, cost_or_none, cost_usd, format_usd
from gateway.domain import ChatChunk, ChatResult, FinishReason, Usage


def price(input_: str = "3", output: str = "15", cached: str | None = None) -> Price:
    return Price(
        provider="openai",
        model="gpt-x",
        effective_from=datetime(2026, 12, 1, tzinfo=UTC),
        input_per_mtok=Decimal(input_),
        output_per_mtok=Decimal(output),
        cached_input_per_mtok=Decimal(cached if cached is not None else input_),
    )


# --- the arithmetic -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("usage", "expected"),
    [
        # 1000 x $3 + 500 x $15, per million tokens.
        (Usage(1000, 500), "0.0105"),
        # 200 uncached x $3 + 800 cached x $0.30, per million tokens.
        (Usage(1000, 0, cached_input_tokens=800), "0.00084"),
        # All cached: only the cached price applies to the input.
        (Usage(1000, 100, cached_input_tokens=1000), "0.0018"),
        (Usage(0, 0), "0"),
        # A million of each, a quarter cached: 750k x $3 + 250k x $0.30 + 1M x $15.
        (Usage(1_000_000, 1_000_000, cached_input_tokens=250_000), "17.325"),
        (Usage(7, 3), "0.000066"),
    ],
)
def test_cost_is_exact(usage: Usage, expected: str) -> None:
    assert cost_usd(usage, price(cached="0.30")) == Decimal(expected)


def test_cost_always_has_nano_dollar_precision() -> None:
    for usage in [Usage(1, 0), Usage(123_457, 89), Usage(0, 0)]:
        cost = cost_usd(usage, price("0.15", "0.6"))
        assert cost.as_tuple().exponent == USD_QUANTUM.as_tuple().exponent == -9


def test_rounding_is_half_even_at_the_nano_dollar() -> None:
    # $0.0005 per million tokens: one token costs exactly half a nano-dollar.
    half_nano = price("0.0005", "0")

    assert cost_usd(Usage(1, 0), half_nano) == Decimal("0.000000000")  # 0.5 -> 0 (even)
    assert cost_usd(Usage(3, 0), half_nano) == Decimal("0.000000002")  # 1.5 -> 2 (even)
    assert cost_usd(Usage(5, 0), half_nano) == Decimal("0.000000002")  # 2.5 -> 2 (even)
    # Anything past the half rounds the usual way.
    assert cost_usd(Usage(1, 0), price("0.0006", "0")) == Decimal("0.000000001")


def test_floats_would_get_this_wrong() -> None:
    # The same sum as binary floats: 0.1 + 0.2 per million, for a million tokens each.
    cost = cost_usd(
        Usage(2_000_000, 1_000_000, cached_input_tokens=1_000_000),
        price("0.2", "0.2", cached="0.1"),
    )

    assert cost == Decimal("0.5")
    assert 0.1 + 0.2 != 0.3  # what Decimal spares us


def test_more_cached_than_input_tokens_never_costs_less_than_all_cached() -> None:
    # A provider reporting nonsense must not drive a cost negative or below "all cached".
    usage = Usage(100, 0, cached_input_tokens=500)

    assert cost_usd(usage, price(cached="1")) == cost_usd(
        Usage(100, 0, cached_input_tokens=100), price(cached="1")
    )


def test_no_price_means_no_cost() -> None:
    assert cost_or_none(Usage(10, 10), None) is None
    assert cost_or_none(Usage(10, 10), price()) == cost_usd(Usage(10, 10), price())


@pytest.mark.parametrize(
    ("amount", "text"),
    [
        ("0.000002100", "0.0000021"),
        ("0E-9", "0"),
        ("0.000000001", "0.000000001"),
        ("12.500000000", "12.5"),
        ("1000.000000000", "1000"),  # never "1E+3"
    ],
)
def test_format_usd_is_plain_decimal_text(amount: str, text: str) -> None:
    assert format_usd(Decimal(amount)) == text


# --- on the wire and in the context --------------------------------------------------------------


def result(usage: Usage) -> ChatResult:
    return ChatResult(model="m", content="hi", finish_reason=FinishReason.STOP, usage=usage)


def test_the_completion_carries_the_cost_and_cached_tokens() -> None:
    completion = to_chat_completion(
        result(Usage(100, 5, cached_input_tokens=60)), id="c", created=1, cost=Decimal("0.00042")
    )

    usage = completion.model_dump(mode="json")["usage"]
    assert usage == {
        "prompt_tokens": 100,
        "completion_tokens": 5,
        "total_tokens": 105,
        "prompt_tokens_details": {"cached_tokens": 60},
        "cost_usd": "0.00042",
    }


def test_without_a_cost_or_cached_tokens_usage_is_plain_openai() -> None:
    completion = to_chat_completion(result(Usage(3, 1)), id="c", created=1)

    assert completion.model_dump(mode="json")["usage"] == {
        "prompt_tokens": 3,
        "completion_tokens": 1,
        "total_tokens": 4,
    }


def test_only_the_usage_chunk_carries_the_cost() -> None:
    chunk = ChatChunk(finish_reason=FinishReason.STOP, usage=Usage(3, 1))

    finish, usage = to_chat_completion_chunks(
        chunk, id="c", created=1, model="m", cost=Decimal("0.000001")
    )

    assert finish.usage is None
    assert usage.usage is not None
    assert usage.model_dump(mode="json")["usage"]["cost_usd"] == "0.000001"


def test_the_context_reports_the_cost_in_a_header_and_the_log() -> None:
    context = RequestContext(request_id="r")
    context.record_attempt("mock", "mock-small")
    context.record_usage(Usage(10, 2), estimated=True, cost=Decimal("0.000002000"))

    assert context.response_headers()["x-cost-usd"] == "0.000002"
    fields = context.log_fields()
    assert fields["cost_usd"] == "0.000002"
    assert fields["usage_estimated"] is True


def test_no_cost_no_header() -> None:
    context = RequestContext(request_id="r")
    context.record_attempt("mock", "mock-small")
    context.record_usage(Usage(10, 2), estimated=False)

    assert "x-cost-usd" not in context.response_headers()
    assert "cost_usd" not in context.log_fields()
