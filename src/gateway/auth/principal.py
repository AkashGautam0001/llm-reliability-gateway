"""Who a request is from, once authenticated."""

import uuid
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Principal:
    """The caller behind an authenticated request.

    Everything later stages key on (rate limits, budgets, cache scoping, usage) comes
    from here, never from anything else the client sent.
    """

    tenant_id: uuid.UUID
    tenant_name: str
    key_id: uuid.UUID
    key_prefix: str  # public: safe for logs, unlike the key itself
