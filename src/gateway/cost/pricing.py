"""What each provider model costs, and since when: a versioned price table.

Prices change (providers cut them, new snapshots launch), and a request must be costed
at the price that was in force *when it was made*, not at today's. So every model keeps
its whole price history, each entry with an ``effective_from``, and ``price_at`` finds
the entry in force at a given moment. Adding a new price never changes what an earlier
request costs: its lookup still lands on the old entry.

Money is ``decimal.Decimal``, never ``float``. A float is binary: 0.1 is stored as
0.1000000000000000055511151231257827..., and summing millions of tiny per-request costs
drifts away from what the provider bills. A Decimal holds 0.1 exactly. Even the YAML is
read that way: ``0.15`` in the file becomes ``Decimal("0.15")`` straight from its text,
never passing through a float on the way.

The table lives in ``config/pricing.yaml``, in git: a price change is a reviewed diff,
and its history is the file's history.
"""

from bisect import bisect_right
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime, time
from decimal import Decimal, InvalidOperation
from operator import attrgetter
from pathlib import Path
from typing import Annotated, Any, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from gateway.core.config_files import StrictLoader, describe_errors

# Prices are quoted per million tokens, as every provider publishes them.
TOKENS_PER_PRICE_UNIT = 1_000_000


@dataclass(frozen=True, slots=True, kw_only=True)
class Price:
    """One model's prices, in USD per million tokens, from ``effective_from`` on.

    ``cached_input_per_mtok`` is the price of input tokens read from the provider's
    prompt cache; the same as ``input_per_mtok`` for a model with no cache discount.
    """

    provider: str
    model: str
    effective_from: datetime  # timezone-aware, UTC
    input_per_mtok: Decimal
    output_per_mtok: Decimal
    cached_input_per_mtok: Decimal


class PriceTable:
    """Every model's price history; immutable once built. Lookups are O(log n)."""

    def __init__(self, prices: Iterable[Price], *, version: int = 0) -> None:
        self.version = version
        histories: dict[tuple[str, str], list[Price]] = {}
        for price in prices:
            if price.effective_from.tzinfo is None:
                msg = f"{price.provider}/{price.model}: effective_from must be timezone-aware"
                raise ValueError(msg)
            histories.setdefault((price.provider, price.model), []).append(price)
        for (provider, model), history in histories.items():
            history.sort(key=attrgetter("effective_from"))
            starts = [price.effective_from for price in history]
            if len(set(starts)) != len(starts):
                msg = f"{provider}/{model}: two prices take effect at the same moment"
                raise ValueError(msg)
        # Tuples: sorted by effective_from, and no one can append to them afterwards.
        self._histories = {pair: tuple(history) for pair, history in histories.items()}

    def __repr__(self) -> str:
        return f"PriceTable(version={self.version}, models={len(self._histories)})"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PriceTable):
            return NotImplemented
        return self.version == other.version and self._histories == other._histories

    def __hash__(self) -> int:
        return hash((self.version, self.models))

    @property
    def models(self) -> frozenset[tuple[str, str]]:
        """Every (provider, model) with at least one price, current or not."""
        return frozenset(self._histories)

    def history(self, provider: str, model: str) -> tuple[Price, ...]:
        """The model's prices, oldest first; empty if it has none."""
        return self._histories.get((provider, model), ())

    def price_at(self, provider: str, model: str, when: datetime) -> Price | None:
        """The price in force at ``when``, or None: an unknown model, or a moment before
        its first price took effect.

        A price takes effect *at* its ``effective_from``: a request made at exactly that
        moment already pays the new price.
        """
        if when.tzinfo is None:
            # A naive datetime is ambiguous (whose midnight?), and comparing it with the
            # table's aware ones would raise anyway, but less clearly.
            msg = "when must be timezone-aware"
            raise ValueError(msg)
        history = self._histories.get((provider, model), ())
        # bisect_right: the number of prices that took effect at or before ``when``. The
        # last of those is the one in force. The list is sorted, so this is a binary
        # search, however long a model's history grows.
        index = bisect_right(history, when, key=attrgetter("effective_from"))
        return history[index - 1] if index else None


# --- the file ---------------------------------------------------------------------------------


class PricingConfigError(Exception):
    """The price table can't be used. The message lists every problem found."""


Money = Annotated[Decimal, Field(ge=0, allow_inf_nan=False)]


class _Entry(BaseModel):
    """One price in the file. Lax on types (YAML gives ints, Decimals or strings for
    numbers), strict on keys."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    effective_from: datetime
    input_per_mtok: Money
    output_per_mtok: Money
    cached_input_per_mtok: Money | None = None

    @field_validator("effective_from", mode="before")
    @classmethod
    def _date_means_midnight_utc(cls, value: object) -> object:
        # An unquoted 2026-12-01 in YAML is a date: the price starts at midnight UTC.
        if isinstance(value, date) and not isinstance(value, datetime):
            return datetime.combine(value, time(), tzinfo=UTC)
        return value

    @field_validator("effective_from")
    @classmethod
    def _aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            msg = "needs a timezone: write a date (2026-12-01) or a UTC time (...T09:00:00Z)"
            raise ValueError(msg)
        return value.astimezone(UTC)

    @model_validator(mode="after")
    def _cache_is_a_discount(self) -> Self:
        cached = self.cached_input_per_mtok
        if cached is not None and cached > self.input_per_mtok:
            msg = "cached_input_per_mtok must not exceed input_per_mtok"
            raise ValueError(msg)
        return self


class _PriceFile(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    version: int = Field(ge=1)
    # provider -> model -> its prices, in any order.
    prices: dict[str, dict[str, Annotated[list[_Entry], Field(min_length=1)]]]

    @model_validator(mode="after")
    def _one_price_per_moment(self) -> Self:
        for provider, models in self.prices.items():
            for model, entries in models.items():
                starts = [entry.effective_from for entry in entries]
                if len(set(starts)) != len(starts):
                    msg = f"{provider}/{model}: two prices take effect at the same moment"
                    raise ValueError(msg)
        return self

    def table(self) -> PriceTable:
        return PriceTable(
            (
                Price(
                    provider=provider,
                    model=model,
                    effective_from=entry.effective_from,
                    input_per_mtok=entry.input_per_mtok,
                    output_per_mtok=entry.output_per_mtok,
                    cached_input_per_mtok=(
                        entry.input_per_mtok
                        if entry.cached_input_per_mtok is None
                        else entry.cached_input_per_mtok
                    ),
                )
                for provider, models in self.prices.items()
                for model, entries in models.items()
                for entry in entries
            ),
            version=self.version,
        )


class _DecimalLoader(StrictLoader):
    """Reads YAML floats as ``Decimal`` from their text: ``0.15`` is exactly 0.15."""


def _construct_decimal(loader: _DecimalLoader, node: yaml.ScalarNode) -> Decimal:
    text = str(loader.construct_scalar(node))
    try:
        return Decimal(text.replace("_", ""))  # YAML 1.1 allows 1_000.5
    except InvalidOperation:  # .inf, .nan: not a price
        raise yaml.constructor.ConstructorError(
            None, None, f"{text!r} is not a finite number", node.start_mark
        ) from None


_DecimalLoader.add_constructor("tag:yaml.org,2002:float", _construct_decimal)


def parse_price_table(data: Mapping[str, Any]) -> PriceTable:
    """Validate already-parsed pricing data."""
    try:
        return _PriceFile.model_validate(data).table()
    except ValidationError as exc:
        count = exc.error_count()
        msg = f"invalid price table ({count} problem{'s' if count > 1 else ''}):\n"
        raise PricingConfigError(msg + describe_errors(exc)) from None


def load_price_table(path: Path) -> PriceTable:
    """Read, parse and validate the price table at ``path``."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        msg = f"cannot read price table {path}: {exc.strerror or exc}"
        raise PricingConfigError(msg) from None
    except UnicodeDecodeError as exc:
        msg = f"price table {path} is not UTF-8 text: {exc}"
        raise PricingConfigError(msg) from None
    try:
        data = yaml.load(text, Loader=_DecimalLoader)  # noqa: S506 - a SafeLoader subclass
    except yaml.YAMLError as exc:
        msg = f"price table {path} is not valid YAML: {exc}"
        raise PricingConfigError(msg) from None
    if not isinstance(data, dict):
        msg = f"price table {path} must be a mapping at the top level"
        raise PricingConfigError(msg)
    try:
        return parse_price_table(data)
    except PricingConfigError as exc:
        raise PricingConfigError(f"{path}: {exc}") from None


def unpriced(
    table: PriceTable, models: Iterable[tuple[str, str]], when: datetime
) -> list[tuple[str, str]]:
    """The (provider, model) pairs with no price in force at ``when``, sorted."""
    return sorted({pair for pair in models if table.price_at(*pair, when) is None})
