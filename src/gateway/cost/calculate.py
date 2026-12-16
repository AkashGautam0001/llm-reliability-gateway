"""What one request cost, in USD, from its token usage and the price in force.

The arithmetic is exact (``Decimal``), and the result is rounded once, at the end, to a
billionth of a dollar (a nano-dollar). That is far below a cent, so rounding never
shows on a bill, but it is fixed: the same usage always costs the same, printed the
same, and sums of costs don't grow ever-longer fractions.

Rounding is ``ROUND_HALF_EVEN`` (banker's rounding): a cost exactly halfway between two
nano-dollars goes to the even one. Rounding half *up* would round every tie the same
way, and over millions of requests those ties add up to a bias; half-even cancels out.
"""

from decimal import ROUND_HALF_EVEN, Decimal
from typing import Final

from gateway.cost.pricing import TOKENS_PER_PRICE_UNIT, Price
from gateway.domain import Usage

USD_QUANTUM: Final = Decimal("0.000000001")  # one nano-dollar


def cost_usd(usage: Usage, price: Price) -> Decimal:
    """The cost of ``usage`` at ``price``, rounded to the nano-dollar.

    Input tokens read from the provider's prompt cache are charged at the cached price,
    the rest at the input price. The cached count is capped at the input count, so a
    provider reporting more cached tokens than input tokens can't make a cost negative.
    """
    cached = min(max(0, usage.cached_input_tokens), usage.input_tokens)
    uncached = usage.input_tokens - cached
    per_mtok = (
        uncached * price.input_per_mtok
        + cached * price.cached_input_per_mtok
        + usage.output_tokens * price.output_per_mtok
    )
    return (per_mtok / TOKENS_PER_PRICE_UNIT).quantize(USD_QUANTUM, rounding=ROUND_HALF_EVEN)


def cost_or_none(usage: Usage, price: Price | None) -> Decimal | None:
    """The cost, or None when there is no price to cost it at."""
    return None if price is None else cost_usd(usage, price)


def format_usd(amount: Decimal) -> str:
    """A cost as plain decimal text, without trailing zeros or an exponent.

    ``str(Decimal("0.000000900"))`` is ``"9.00E-7"``: valid, but not what a header or a
    log reader expects. This gives ``"0.0000009"``; zero is ``"0"``.
    """
    normalized = amount.normalize()
    return "0" if normalized.is_zero() else format(normalized, "f")
