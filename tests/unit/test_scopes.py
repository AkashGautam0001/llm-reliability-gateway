import pytest

from gateway.auth.principal import ALL_ALIASES, Scopes
from gateway.core.errors import AliasNotAllowedError


def test_the_default_is_nothing() -> None:
    scopes = Scopes()

    assert not scopes.allows_alias("fast")
    assert not scopes.admin


def test_listed_aliases_only() -> None:
    scopes = Scopes(aliases=frozenset({"fast"}))

    assert scopes.allows_alias("fast")
    assert not scopes.allows_alias("smart")
    assert not scopes.allows_alias("FAST")  # exact names, no case folding


def test_the_wildcard_allows_every_alias_even_future_ones() -> None:
    scopes = Scopes(aliases=frozenset({ALL_ALIASES}))

    assert scopes.allows_alias("fast")
    assert scopes.allows_alias("added-next-year")


def test_admin_implies_no_alias() -> None:
    assert not Scopes(admin=True).allows_alias("fast")


def test_visible_filters_and_keeps_order() -> None:
    scopes = Scopes(aliases=frozenset({"smart", "fast"}))

    assert scopes.visible(["cheap", "fast", "smart"]) == ["fast", "smart"]


def test_require_alias_raises_a_403_naming_the_alias() -> None:
    with pytest.raises(AliasNotAllowedError, match="'smart'") as exc_info:
        Scopes(aliases=frozenset({"fast"})).require_alias("smart")

    assert exc_info.value.status == 403
    assert exc_info.value.code == "alias_not_allowed"


def test_require_alias_passes_when_allowed() -> None:
    Scopes(aliases=frozenset({"fast"})).require_alias("fast")
