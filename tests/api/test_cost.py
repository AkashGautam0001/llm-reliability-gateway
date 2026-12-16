"""Cost on chat responses: ``X-Cost-USD`` and ``usage.cost_usd``, streamed or not."""

import io
import json
import logging
from collections.abc import Iterator
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

import httpx2
import pytest
from fastapi import FastAPI

from gateway.api.dependencies import get_prices, get_providers
from gateway.cost import Price, PriceTable
from gateway.domain import ChatChunk, ErrorCategory, ProviderError, Usage
from tests.fakes import FakeProvider

URL = "/v1/chat/completions"


def chat(**extra: Any) -> dict[str, Any]:
    return {"model": "fast", "messages": [{"role": "user", "content": "hi"}], **extra}


def mock_small(effective_from: datetime, input_: str, output: str) -> Price:
    return Price(
        provider="mock",
        model="mock-small",  # what the shipped routing serves "fast" with
        effective_from=effective_from,
        input_per_mtok=Decimal(input_),
        output_per_mtok=Decimal(output),
        cached_input_per_mtok=Decimal(input_),
    )


NOW = datetime.now(UTC)
# In force now: $1 in, $2 out per million. A rise to $100/$200 takes effect tomorrow.
PRICES = PriceTable(
    [
        mock_small(NOW - timedelta(days=30), "1", "2"),
        mock_small(NOW + timedelta(days=1), "100", "200"),
    ]
)
# The fake reports 5 input and 4 output tokens: 5 x $1 + 4 x $2 per million.
EXPECTED = "0.000013"


@pytest.fixture
def fake(app: FastAPI) -> Iterator[FakeProvider]:
    provider = FakeProvider(name="mock")
    app.dependency_overrides[get_providers] = lambda: {"mock": provider}
    app.dependency_overrides[get_prices] = lambda: PRICES
    yield provider
    app.dependency_overrides.clear()


@pytest.fixture
def log_buffer(app: FastAPI) -> io.StringIO:
    [handler] = logging.getLogger().handlers
    assert isinstance(handler, logging.StreamHandler)
    buffer = io.StringIO()
    handler.setStream(buffer)
    return buffer


def access_log(buffer: io.StringIO) -> dict[str, Any]:
    records = [json.loads(line) for line in buffer.getvalue().splitlines()]
    (access,) = [r for r in records if r["event"] == "request"]
    return access


def stream_chunks(response: httpx2.Response) -> list[dict[str, Any]]:
    payloads = [line.removeprefix("data: ") for line in response.text.split("\n\n") if line]
    return [json.loads(p) for p in payloads if p != "[DONE]"]


async def test_a_completion_reports_its_cost_at_todays_price(
    client: httpx2.AsyncClient, fake: FakeProvider, log_buffer: io.StringIO
) -> None:
    response = await client.post(URL, json=chat())

    assert response.status_code == 200
    assert response.headers["x-cost-usd"] == EXPECTED  # not tomorrow's price
    assert response.json()["usage"]["cost_usd"] == EXPECTED
    assert access_log(log_buffer)["cost_usd"] == EXPECTED


async def test_cached_input_is_charged_at_the_cached_price(
    client: httpx2.AsyncClient, fake: FakeProvider, app: FastAPI
) -> None:
    discounted = PriceTable(
        [
            Price(
                provider="mock",
                model="mock-small",
                effective_from=NOW - timedelta(days=1),
                input_per_mtok=Decimal("1"),
                output_per_mtok=Decimal("2"),
                cached_input_per_mtok=Decimal("0.1"),
            )
        ]
    )
    app.dependency_overrides[get_prices] = lambda: discounted
    fake.result = replace(fake.result, usage=Usage(1000, 0, cached_input_tokens=900))

    response = await client.post(URL, json=chat())

    # 100 x $1 + 900 x $0.10, per million tokens.
    assert response.headers["x-cost-usd"] == "0.00019"
    assert response.json()["usage"]["prompt_tokens_details"] == {"cached_tokens": 900}


async def test_a_model_without_a_price_is_served_but_not_costed(
    client: httpx2.AsyncClient, fake: FakeProvider, app: FastAPI, log_buffer: io.StringIO
) -> None:
    app.dependency_overrides[get_prices] = lambda: PriceTable([])

    response = await client.post(URL, json=chat())

    assert response.status_code == 200
    assert "x-cost-usd" not in response.headers
    assert "cost_usd" not in response.json()["usage"]
    assert "cost_usd" not in access_log(log_buffer)


async def test_a_failed_request_has_no_cost(
    client: httpx2.AsyncClient, fake: FakeProvider, log_buffer: io.StringIO
) -> None:
    fake.error = ProviderError(ErrorCategory.BAD_REQUEST, "no", provider="mock", status=400)

    response = await client.post(URL, json=chat())

    assert response.status_code == 400
    assert "x-cost-usd" not in response.headers
    assert "cost_usd" not in access_log(log_buffer)


async def test_a_stream_reports_its_cost_in_the_usage_chunk_and_the_log(
    client: httpx2.AsyncClient, fake: FakeProvider, log_buffer: io.StringIO
) -> None:
    response = await client.post(
        URL, json=chat(stream=True, stream_options={"include_usage": True})
    )

    # The headers left before the usage was known.
    assert "x-cost-usd" not in response.headers
    usage_chunk = stream_chunks(response)[-1]
    assert usage_chunk["usage"]["cost_usd"] == EXPECTED
    log = access_log(log_buffer)
    assert log["cost_usd"] == EXPECTED
    assert log["usage_estimated"] is False


async def test_a_stream_cut_short_is_costed_on_the_estimate(
    client: httpx2.AsyncClient, fake: FakeProvider, log_buffer: io.StringIO
) -> None:
    fake.chunks = (
        ChatChunk(content="Hello"),
        ProviderError(ErrorCategory.SERVER, "cut", provider="mock", status=200),
    )

    await client.post(URL, json=chat(stream=True))

    log = access_log(log_buffer)
    assert log["usage_estimated"] is True
    # The estimate: "hi" is 1 input token, "Hello" 2 output tokens: 1 x $1 + 2 x $2.
    assert (log["input_tokens"], log["output_tokens"]) == (1, 2)
    assert log["cost_usd"] == "0.000005"
