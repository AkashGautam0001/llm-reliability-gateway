"""Base class for request-side wire models."""

from pydantic import BaseModel, ConfigDict


class StrictModel(BaseModel):
    """Request-side models are strict in two ways.

    * ``extra="forbid"``: an unknown field is an error, so a typo like ``"contnet"`` is
      not silently dropped.
    * ``strict=True``: no type coercion, so ``"stream": "yes"`` or ``"max_tokens": "10"``
      is an error instead of quietly becoming ``True`` or ``10``. (An integer is still
      accepted where a float is expected: ``"temperature": 1`` is fine.)
    """

    model_config = ConfigDict(extra="forbid", strict=True)
