"""Which requests may be answered from, and stored in, the response cache.

Caching a reply means promising the next caller the same answer. That only holds where
the caller expects one answer:

* ``temperature: 0``, which asks for the most likely reply every time, or an explicit
  opt-in (``X-Cache-Opt-In: true``) from a caller happy to reuse a sampled reply;
* no tools, unless the alias allows them (``allow_tools``): a tool call is usually a
  step in an agent loop, and repeating a stale step is worse than paying for a new one;
* not ``Cache-Control: no-cache`` (or ``no-store``), the client's standard way to say
  "fresh answer, please".

And, before all of it, the alias must have caching enabled in the routing config.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Final, Self

from gateway.domain import ChatRequest
from gateway.routing.config import CacheConfig

OPT_IN_HEADER: Final = "x-cache-opt-in"
_TRUE: Final = frozenset({"true", "1"})
_NO_CACHE: Final = frozenset({"no-cache", "no-store"})


class BypassReason(StrEnum):
    """Why a request skips the cache. The values are for logs."""

    DISABLED = "disabled"  # the alias isn't cached
    NO_CACHE = "no_cache"  # the client sent Cache-Control: no-cache / no-store
    NONDETERMINISTIC = "nondeterministic"  # temperature isn't 0, and no opt-in
    TOOLS = "tools"  # the request offers tools, and the alias doesn't allow that


@dataclass(frozen=True, slots=True)
class CacheDirectives:
    """What the client's headers ask of the cache."""

    no_cache: bool = False
    opt_in: bool = False

    @classmethod
    def from_headers(cls, headers: Mapping[str, str]) -> Self:
        """Read the directives from request headers.

        ``headers`` must look names up case-insensitively, as Starlette's ``Headers``
        does. ``Cache-Control`` is a comma-separated list of directives, matched without
        regard to case; any argument (``no-cache="x"``) is ignored.
        """
        directives = {
            part.split("=", 1)[0].strip().lower()
            for part in headers.get("cache-control", "").split(",")
        }
        opt_in = headers.get(OPT_IN_HEADER, "").strip().lower() in _TRUE
        return cls(no_cache=bool(directives & _NO_CACHE), opt_in=opt_in)


def bypass_reason(
    request: ChatRequest, config: CacheConfig, directives: CacheDirectives
) -> BypassReason | None:
    """Why ``request`` must skip the cache, or None if it may use it.

    The reasons are checked in a fixed order, so the one logged is predictable: the
    alias's setting first, then the client's headers, then the request itself.
    """
    if not config.enabled:
        return BypassReason.DISABLED
    if directives.no_cache:
        return BypassReason.NO_CACHE
    # None is the provider's default temperature, which is not 0 (OpenAI's is 1).
    if request.temperature != 0 and not directives.opt_in:
        return BypassReason.NONDETERMINISTIC
    if request.tools and not config.allow_tools:
        return BypassReason.TOOLS
    return None
