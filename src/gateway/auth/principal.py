"""Who a request is from, once authenticated, and what that caller may do."""

import uuid
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Final

from gateway.core.budgets import Budget
from gateway.core.errors import AliasNotAllowedError

# In a key's alias list: every alias, including ones added to the routing config later.
ALL_ALIASES: Final = "*"


@dataclass(frozen=True, slots=True)
class Scopes:
    """What a key may do. The default is nothing: least privilege.

    ``aliases`` are the model aliases the key may call and see (``*`` for all). A
    ``frozenset`` because the only question ever asked of it is membership, which is
    O(1) and can't be confused by order or duplicates. ``admin`` opens the management
    endpoints; it does not imply any alias.
    """

    aliases: frozenset[str] = frozenset()
    admin: bool = False

    def allows_alias(self, alias: str) -> bool:
        return ALL_ALIASES in self.aliases or alias in self.aliases

    def require_alias(self, alias: str) -> None:
        """``AliasNotAllowedError`` (403) unless the key may use ``alias``.

        Checked before the alias is looked up, so a key learns nothing about aliases
        outside its scope, not even whether they exist.
        """
        if not self.allows_alias(alias):
            raise AliasNotAllowedError(f"This API key may not use the model {alias!r}.")

    def visible(self, aliases: Iterable[str]) -> list[str]:
        """The aliases this key may see, in the order given."""
        return [alias for alias in aliases if self.allows_alias(alias)]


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
    scopes: Scopes = Scopes()
    # This key's requests per minute; None means the gateway's configured default.
    rpm_limit: int | None = None
    # The spending budgets its requests count against (its own and its tenant's); none
    # means spending is unlimited.
    budgets: tuple[Budget, ...] = ()
