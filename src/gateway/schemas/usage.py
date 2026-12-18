"""``GET /v1/usage``: its query parameters and its response."""

from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from gateway.schemas.chat import UsdText
from gateway.usage.repository import GroupBy


class UsageQuery(BaseModel):
    """Query parameters. Unknown ones are refused, so a typo (``?form=``) isn't
    silently ignored."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    # `from` is a Python keyword: the field is from_, the parameter `from`.
    from_: date | None = Field(
        default=None,
        alias="from",
        description="First UTC day, inclusive (YYYY-MM-DD). Default: 29 days before `to`.",
    )
    to: date | None = Field(
        default=None, description="Last UTC day, inclusive (YYYY-MM-DD). Default: today."
    )
    group_by: GroupBy = Field(
        default=GroupBy.DAY, description="One entry per `day`, or per `model` alias."
    )
    key: str | None = Field(
        default=None,
        min_length=1,
        max_length=32,
        description=(
            "Another key's public prefix, for admin keys: usage of any key in the "
            "caller's tenant. Default: the calling key."
        ),
    )


def _absent(value: object) -> bool:
    return value is None


class UsageTotals(BaseModel):
    requests: int
    errors: int = Field(description="Requests that failed, including streams cut short.")
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int
    cost_usd: UsdText = Field(description="In USD, as exact decimal text.")


class UsageEntry(UsageTotals):
    # One or the other, as grouped.
    day: date | None = Field(default=None, exclude_if=_absent)
    model: str | None = Field(default=None, exclude_if=_absent)


class UsageReport(BaseModel):
    model_config = ConfigDict(serialize_by_alias=True)

    object: Literal["usage"] = "usage"
    key: str = Field(description="The public prefix of the key this usage is for.")
    from_: date = Field(serialization_alias="from")
    to: date
    group_by: GroupBy
    data: list[UsageEntry] = Field(
        description="Days or models with any requests; the others are left out."
    )
    total: UsageTotals
