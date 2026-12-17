"""The response cache on the chat endpoint: decide, look up, store.

``cache_slot`` runs once the candidates are known (so the alias exists and can serve the
request) and before anything is reserved: a hit costs nothing, so it must not hold rate
or budget capacity. An eligible request gets a slot, its place in the cache; the endpoint
reads the slot before calling upstream and writes it after a complete answer, never after
an error. Identical non-streamed misses in flight together share one upstream call
through the slot (see ``gateway.cache.coalesce``).
"""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from fastapi import Request

from gateway.auth.principal import Principal
from gateway.cache import CacheDirectives, bypass_reason, cache_key, resolved_model
from gateway.cache.coalesce import Flight, Singleflight
from gateway.cache.store import CachedCompletion, CacheStatus, ResponseCache
from gateway.core.context import RequestContext
from gateway.domain import ChatRequest, ChatResult
from gateway.routing import Router


@dataclass(frozen=True, slots=True)
class CacheSlot:
    """Where one request's answer is cached, and for how long."""

    cache: ResponseCache
    key: str
    ttl_s: int
    flights: Singleflight[CachedCompletion]

    async def get(self) -> CachedCompletion | None:
        return await self.cache.get(self.key)

    async def put_result(self, provider: str, result: ChatResult) -> CachedCompletion:
        """Store ``result``, the complete answer ``provider`` gave."""
        entry = CachedCompletion(provider=provider, result=result)
        await self.cache.put(self.key, entry, ttl_s=self.ttl_s)
        return entry

    def coalesce(self, call: Callable[[], Awaitable[CachedCompletion]]) -> Flight[CachedCompletion]:
        """Join the identical request's call in flight, or start ``call`` as it."""
        return self.flights.join(self.key, call)


def cache_slot(
    http_request: Request,
    principal: Principal,
    request: ChatRequest,
    routes: Router,
    context: RequestContext,
) -> CacheSlot | None:
    """The request's slot in the cache, or None if it mustn't use it.

    A request that may not use it is marked ``BYPASS`` on the context, with the reason
    for the log. None, unmarked, when the gateway runs without a cache.
    """
    cache: ResponseCache | None = http_request.app.state.response_cache
    if cache is None:
        return None
    config = routes.config.cache_for(request.model)
    directives = CacheDirectives.from_headers(http_request.headers)
    reason = bypass_reason(request, config, directives)
    if reason is not None:
        context.record_cache(CacheStatus.BYPASS, reason)
        return None
    model = resolved_model(routes.config, request.model)
    key = cache_key(principal.tenant_id, model, request)
    return CacheSlot(cache, key, config.ttl_s, http_request.app.state.coalescer)
