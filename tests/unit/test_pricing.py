"""The price table: lookups in time, exact decimals, the shipped file and every rule."""

import copy
import re
from datetime import UTC, date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from gateway.cost import (
    Price,
    PriceTable,
    PricingConfigError,
    load_price_table,
    parse_price_table,
    unpriced,
)
from gateway.main import create_app
from gateway.routing import load_routing_config
from gateway.settings import Settings

ROOT = Path(__file__).parents[2]
SHIPPED = ROOT / "config" / "pricing.yaml"

DEC_1 = datetime(2026, 12, 1, tzinfo=UTC)
DEC_15 = datetime(2026, 12, 15, tzinfo=UTC)


def price(effective_from: datetime, input_: str, output: str, cached: str | None = None) -> Price:
    return Price(
        provider="openai",
        model="gpt-x",
        effective_from=effective_from,
        input_per_mtok=Decimal(input_),
        output_per_mtok=Decimal(output),
        cached_input_per_mtok=Decimal(cached or input_),
    )


def valid() -> dict[str, Any]:
    """A small valid file's data; each test breaks one thing in a copy."""
    return {
        "version": 2,
        "prices": {
            "openai": {
                "gpt-x": [
                    {
                        "effective_from": date(2026, 12, 1),
                        "input_per_mtok": "1",
                        "output_per_mtok": "4",
                    }
                ]
            }
        },
    }


def problems(data: dict[str, Any]) -> str:
    with pytest.raises(PricingConfigError) as error:
        parse_price_table(data)
    return str(error.value)


# --- lookups in time ----------------------------------------------------------------------------


def test_a_price_change_leaves_historical_lookups_unchanged() -> None:
    old = price(DEC_1, "3", "15")
    request_made = DEC_1 + timedelta(days=3)
    before = PriceTable([old]).price_at("openai", "gpt-x", request_made)

    # The provider cuts its prices; the table gains an entry.
    after_cut = PriceTable([old, price(DEC_15, "2.5", "10")])

    assert after_cut.price_at("openai", "gpt-x", request_made) == before == old
    assert after_cut.price_at("openai", "gpt-x", DEC_15 + timedelta(days=1)) == price(
        DEC_15, "2.5", "10"
    )


def test_a_new_price_applies_from_the_exact_moment_it_takes_effect() -> None:
    table = PriceTable([price(DEC_1, "3", "15"), price(DEC_15, "2.5", "10")])
    one_microsecond = timedelta(microseconds=1)

    assert table.price_at("openai", "gpt-x", DEC_15 - one_microsecond).input_per_mtok == 3  # type: ignore[union-attr]
    assert table.price_at("openai", "gpt-x", DEC_15).input_per_mtok == Decimal("2.5")  # type: ignore[union-attr]


def test_no_price_before_the_first_or_for_an_unknown_model() -> None:
    table = PriceTable([price(DEC_1, "1", "2")])

    assert table.price_at("openai", "gpt-x", DEC_1 - timedelta(seconds=1)) is None
    assert table.price_at("openai", "gpt-y", DEC_15) is None
    assert table.price_at("anthropic", "gpt-x", DEC_15) is None


def test_entries_given_out_of_order_are_looked_up_in_time_order() -> None:
    entries = [price(DEC_1 + timedelta(days=d), str(d), "1") for d in (20, 0, 10, 5, 15)]
    table = PriceTable(entries)

    assert [p.effective_from.day for p in table.history("openai", "gpt-x")] == [1, 6, 11, 16, 21]
    for day, expected in [(1, 0), (5, 0), (6, 5), (12, 10), (31, 20)]:
        when = datetime(2026, 12, day, 12, tzinfo=UTC)
        assert table.price_at("openai", "gpt-x", when).input_per_mtok == expected  # type: ignore[union-attr]


def test_lookups_compare_instants_not_wall_clock_times() -> None:
    table = PriceTable([price(DEC_1, "1", "1"), price(DEC_15, "2", "2")])
    # 14 Dec 20:00 in New York (UTC-5) is already 15 Dec 01:00 UTC.
    new_york = timezone(timedelta(hours=-5))

    when = datetime(2026, 12, 14, 20, tzinfo=new_york)

    assert table.price_at("openai", "gpt-x", when).input_per_mtok == 2  # type: ignore[union-attr]


def test_a_naive_time_is_refused() -> None:
    table = PriceTable([price(DEC_1, "1", "1")])

    with pytest.raises(ValueError, match="timezone-aware"):
        table.price_at("openai", "gpt-x", datetime(2026, 12, 2))  # naive, on purpose
    with pytest.raises(ValueError, match="timezone-aware"):
        PriceTable([price(datetime(2026, 12, 1), "1", "1")])  # naive, on purpose


def test_two_prices_at_the_same_moment_are_refused() -> None:
    with pytest.raises(ValueError, match="same moment"):
        PriceTable([price(DEC_1, "1", "1"), price(DEC_1, "2", "2")])


def test_unpriced_lists_models_without_a_price_in_force() -> None:
    table = PriceTable([price(DEC_15, "1", "1")])
    models = [("openai", "gpt-x"), ("mock", "mock-small"), ("openai", "gpt-x")]

    assert unpriced(table, models, DEC_1) == [("mock", "mock-small"), ("openai", "gpt-x")]
    assert unpriced(table, models, DEC_15) == [("mock", "mock-small")]


# --- the file ---------------------------------------------------------------------------------


def test_the_shipped_table_prices_every_model_the_shipped_routing_uses() -> None:
    table = load_price_table(SHIPPED)
    routing = load_routing_config(ROOT / "config" / "routing.yaml")
    routed = [(p, m) for p, models in routing.models.items() for m in models]

    assert table.version >= 1
    assert unpriced(table, routed, datetime.now(UTC)) == []


def test_yaml_numbers_are_read_as_exact_decimals(tmp_path: Path) -> None:
    path = tmp_path / "pricing.yaml"
    path.write_text(
        "version: 1\n"
        "prices:\n"
        "  openai:\n"
        "    gpt-x:\n"
        "      - {effective_from: 2026-12-01, input_per_mtok: 0.15, output_per_mtok: 0.6,"
        " cached_input_per_mtok: 0.075}\n"
        "      - {effective_from: 2026-12-15, input_per_mtok: 3, output_per_mtok: 1_000.5}\n",
        encoding="utf-8",
    )

    first, second = load_price_table(path).history("openai", "gpt-x")

    # Through a float, 0.15 would be 0.1499999999999999944488848768742172978818416595458984375.
    assert str(first.input_per_mtok) == "0.15"
    assert str(first.output_per_mtok) == "0.6"
    assert str(first.cached_input_per_mtok) == "0.075"
    assert second.output_per_mtok == Decimal("1000.5")


def test_without_a_cached_price_cached_input_costs_the_same_as_input() -> None:
    (only,) = parse_price_table(valid()).history("openai", "gpt-x")

    assert only.cached_input_per_mtok == only.input_per_mtok == 1


def test_a_date_means_midnight_utc_and_times_are_converted_to_utc() -> None:
    data = valid()
    entries = data["prices"]["openai"]["gpt-x"]
    entries.append(
        {"effective_from": "2026-12-15T09:00:00+05:30", "input_per_mtok": 1, "output_per_mtok": 1}
    )

    first, second = parse_price_table(data).history("openai", "gpt-x")

    assert first.effective_from == DEC_1
    assert second.effective_from == datetime(2026, 12, 15, 3, 30, tzinfo=UTC)
    assert second.effective_from.tzinfo is UTC


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        (lambda e: e.update(input_per_mtok="-1"), "greater than or equal to 0"),
        (lambda e: e.update(output_per_mtok="NaN"), "finite number"),
        (lambda e: e.update(cached_input_per_mtok="2"), "must not exceed input_per_mtok"),
        (lambda e: e.update(effective_from="2026-12-01T00:00:00"), "needs a timezone"),
        (lambda e: e.update(input_per_mtk="1"), "Extra inputs are not permitted"),
        (lambda e: e.pop("output_per_mtok"), "Field required"),
    ],
    ids=["negative", "nan", "cache-dearer", "naive-time", "typo-key", "missing"],
)
def test_bad_entries_are_refused(change: Any, expected: str) -> None:
    data = copy.deepcopy(valid())
    change(data["prices"]["openai"]["gpt-x"][0])

    message = problems(data)

    assert "prices.openai.gpt-x.0" in message
    assert expected in message


def test_two_entries_taking_effect_together_are_refused() -> None:
    data = valid()
    data["prices"]["openai"]["gpt-x"].append(dict(data["prices"]["openai"]["gpt-x"][0]))

    assert "gpt-x: two prices take effect at the same moment" in problems(data)


def test_a_model_with_no_prices_and_a_bad_version_are_refused() -> None:
    data = valid()
    data["version"] = 0
    data["prices"]["openai"]["gpt-y"] = []

    message = problems(data)

    assert "2 problems" in message
    assert "version" in message
    assert "prices.openai.gpt-y" in message


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("version: 1\nprices: {}\nversion: 2\n", "duplicate key 'version'"),
        ("version: 1\nprices: {mock: {m: [{effective_from: 2026-12-01, "
         "input_per_mtok: .inf, output_per_mtok: 1}]}}\n", "not a finite number"),
        ("- just\n- a list\n", "must be a mapping"),
        ("version: [unclosed\n", "not valid YAML"),
    ],
    ids=["duplicate-key", "infinity", "not-a-mapping", "broken-yaml"],
)  # fmt: skip
def test_unusable_files_are_refused(tmp_path: Path, text: str, expected: str) -> None:
    path = tmp_path / "pricing.yaml"
    path.write_text(text, encoding="utf-8")

    with pytest.raises(PricingConfigError, match=expected) as error:
        load_price_table(path)
    assert str(path) in str(error.value)


def test_a_missing_file_is_refused(tmp_path: Path) -> None:
    with pytest.raises(PricingConfigError, match="cannot read price table"):
        load_price_table(tmp_path / "nope.yaml")


# --- wired into the app -------------------------------------------------------------------------


async def test_startup_loads_the_price_table() -> None:
    app = create_app(Settings(_env_file=None, env="test"))

    async with app.router.lifespan_context(app):
        prices: PriceTable = app.state.config_manager.current.prices
        assert ("mock", "mock-small") in prices.models


async def test_startup_fails_on_a_broken_price_table(tmp_path: Path) -> None:
    path = tmp_path / "pricing.yaml"
    path.write_text("version: 1\nprices: {mock: {mock-small: []}}\n", encoding="utf-8")
    app = create_app(Settings(_env_file=None, env="test", pricing_config=path))

    with pytest.raises(PricingConfigError, match=re.escape("prices.mock.mock-small")):
        async with app.router.lifespan_context(app):
            pass  # pragma: no cover - startup must fail first


async def test_a_routed_model_without_a_price_is_logged_not_fatal(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "pricing.yaml"
    path.write_text(
        "version: 1\nprices:\n  mock:\n    mock-small:\n"
        "      - {effective_from: 2026-12-01, input_per_mtok: 1, output_per_mtok: 1}\n",
        encoding="utf-8",
    )
    app = create_app(Settings(_env_file=None, env="test", pricing_config=path))

    async with app.router.lifespan_context(app):
        pass

    warnings = [line for line in capsys.readouterr().out.splitlines() if "price_missing" in line]
    assert len(warnings) == 1
    assert '"model": "mock-large"' in warnings[0]


def test_pricing_path_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GATEWAY_PRICING_CONFIG", "/etc/gateway/pricing.yaml")

    assert Settings(_env_file=None).pricing_config == Path("/etc/gateway/pricing.yaml")
