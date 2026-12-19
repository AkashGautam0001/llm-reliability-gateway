"""Application factory: builds a fully configured FastAPI app from a Settings object."""

import asyncio
import contextlib
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from functools import partial

from fastapi import Depends, FastAPI
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.trace import NoOpTracer

from gateway import __version__
from gateway.api import admin, chat, health, metrics, models, usage
from gateway.api.dependencies import authenticate
from gateway.api.errors import register_exception_handlers
from gateway.api.limits import BodySizeLimitMiddleware
from gateway.api.middleware import RequestContextMiddleware
from gateway.api.overload import LoadSheddingMiddleware
from gateway.auth.authenticator import Authenticator
from gateway.auth.store import SqlKeyStore
from gateway.cache.coalesce import Singleflight
from gateway.cache.store import CachedCompletion, RedisResponseCache
from gateway.core.clock import SYSTEM_CLOCK
from gateway.core.logging import configure_logging, get_logger
from gateway.db import create_db_engine, create_session_factory, ping_database
from gateway.idempotency import RedisIdempotencyStore
from gateway.limits import DegradingRateLimiter, LocalRateLimiter, RateLimiter
from gateway.limits.budget import BudgetLedger
from gateway.limits.reaper import BudgetReaper
from gateway.limits.tokens import warm_up as warm_up_tokenizer
from gateway.live_config import ConfigManager
from gateway.providers import Provider
from gateway.providers.anthropic import AnthropicProvider
from gateway.providers.http import create_http_client
from gateway.providers.mock import MockProvider
from gateway.providers.openai import OpenAIProvider
from gateway.redis import create_redis_client, ping_redis
from gateway.resilience.admission import AdmissionLimiter
from gateway.settings import Settings, get_settings
from gateway.telemetry.metrics import GatewayMetrics
from gateway.telemetry.tracing import (
    TRACER_NAME,
    create_tracer_provider,
    instrument_app,
    instrument_http_client,
    start_export,
)
from gateway.usage import RedisUsagePublisher
from gateway.usage.repository import SqlUsageRepository

log = get_logger("gateway.startup")

# How long shutdown waits for a reaper round in progress, before cancelling it.
REAPER_STOP_TIMEOUT_S = 5.0

# How long shutdown waits for requests that were cancelled (the drain timed out) to settle
# their reservations and record their usage.
REQUEST_SETTLE_TIMEOUT_S = 5.0


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Own the app's long-lived resources.

    Code before ``yield`` runs once at startup, code after it once at shutdown.
    Shared clients (httpx, Redis, the database) are created and closed here.
    """
    settings: Settings = app.state.settings
    tracer_provider: TracerProvider | None = app.state.tracer_provider
    if tracer_provider is not None:
        # Here, not in create_app: this starts the exporter's thread.
        start_export(tracer_provider, settings.tracing)
    # The database engine is a connection pool; creating it opens no connection, so the
    # app starts even while Postgres is still coming up.
    db_engine = create_db_engine(settings.database)
    app.state.db_engine = db_engine
    app.state.db_sessions = create_session_factory(db_engine)
    # What GET /v1/usage reads, from the daily rollup.
    app.state.usage_repository = SqlUsageRepository(app.state.db_sessions)
    # The same for Redis: a lazy pool, so a Redis that is down shows up in /readyz
    # rather than stopping the gateway from starting.
    redis_client = create_redis_client(settings.redis)
    app.state.redis = redis_client
    # None when turned off: the chat route then skips rate limiting altogether.
    # Redis first; per-instance memory at a stricter share while Redis is down.
    rate_limit = settings.rate_limit
    app.state.rate_limiter = (
        DegradingRateLimiter(
            RateLimiter(redis_client),
            LocalRateLimiter(clock=app.state.clock),
            share=rate_limit.local_share,
            cooldown_s=rate_limit.redis_retry_s,
            clock=app.state.clock,
        )
        if rate_limit.enabled
        else None
    )
    # Budgets in Redis only, with no local fallback: they fail closed. None when off.
    budgets_on = settings.budgets.enabled
    app.state.budget_ledger = BudgetLedger(redis_client) if budgets_on else None
    # The response cache, failing open; None when off. With it, the calls in flight
    # that identical misses share.
    cache_on = settings.cache.enabled
    app.state.response_cache = RedisResponseCache(redis_client) if cache_on else None
    app.state.coalescer = Singleflight[CachedCompletion]()
    # Idempotency-Key records; None when off (the header is then ignored).
    idempotency_on = settings.idempotency.enabled
    app.state.idempotency_store = RedisIdempotencyStore(redis_client) if idempotency_on else None
    # One usage event per chat request, to a Redis stream; None when off.
    usage = settings.usage
    usage_publisher = (
        RedisUsagePublisher(
            redis_client, stream=usage.stream, max_len=usage.max_len, max_pending=usage.max_pending
        )
        if usage.enabled
        else None
    )
    app.state.usage_publisher = usage_publisher
    # The tokenizer for token estimates (tokens per minute, budgets); None falls back to
    # a heuristic.
    tpm_on = rate_limit.enabled and rate_limit.tpm_enabled
    app.state.prompt_encoding = await warm_up_tokenizer() if tpm_on or budgets_on else None
    # What /readyz checks. Probes, not clients, so tests can swap in their own.
    app.state.readiness_probes = {
        "postgres": partial(ping_database, db_engine),
        "redis": partial(ping_redis, redis_client),
    }
    authenticator = Authenticator(
        SqlKeyStore(app.state.db_sessions),
        settings.auth,
        env=settings.env,
        clock=app.state.clock,
    )
    app.state.authenticator = authenticator
    reaper: BudgetReaper | None = None
    reaper_task: asyncio.Task[None] | None = None
    try:
        # One pooled client for every upstream call: connections (and their TLS handshakes)
        # are reused across requests. `async with` closes them all on shutdown.
        async with create_http_client(settings.http) as http_client:
            app.state.http_client = http_client
            if tracer_provider is not None:
                instrument_http_client(http_client, tracer_provider)
            # Adapters by name; the routing config may only name these.
            providers: dict[str, Provider] = {"mock": MockProvider(http_client, settings.mock)}
            # Real providers only when their key is configured. A routing config that names
            # one without a key then fails at startup with "unknown provider 'openai'".
            if settings.openai.api_key is not None:
                providers["openai"] = OpenAIProvider(http_client, settings.openai)
            if settings.anthropic.api_key is not None:
                providers["anthropic"] = AnthropicProvider(http_client, settings.anthropic)
            app.state.providers = providers
            # Fail fast: an invalid routing config or price table stops startup with every
            # problem listed, rather than surfacing as errors on the first requests. What
            # is built from them (breakers, retry budgets and bulkheads included) lives
            # in the manager, across requests, until POST /v1/admin/config/reload.
            manager = ConfigManager(
                settings.routing_config,
                settings.pricing_config,
                known_providers=providers.keys(),
                clock=app.state.clock,
            )
            app.state.config_manager = manager
            app.state.metrics.watch(
                config=lambda: manager.current,
                usage=None if usage_publisher is None else usage_publisher.stats,
            )
            # Releases budget reservations whose request died without settling them. A
            # task of the app's own, started last: nothing before it can fail and leave
            # it running.
            if budgets_on:
                budgets = settings.budgets
                reaper = BudgetReaper(
                    redis_client, interval_s=budgets.reaper_interval_s, batch=budgets.reaper_batch
                )
                reaper_task = asyncio.create_task(reaper.run(), name="budget-reaper")
            app.state.budget_reaper = reaper_task
            yield
            # The server has finished or cancelled every request. A cancelled one is still
            # settling, with the clients closed below, so wait for it. Then the shared
            # calls nobody is waiting for any more.
            if not await app.state.admission.wait_idle(REQUEST_SETTLE_TIMEOUT_S):
                log.warning("requests_abandoned", in_flight=app.state.admission.in_flight)
            await app.state.coalescer.aclose()
    finally:
        try:
            # The reaper first: it uses Redis, which is closed last. Asked to stop, so a
            # round in progress finishes; cancelled only if it doesn't in time.
            if reaper is not None and reaper_task is not None:
                reaper.stop()
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(reaper_task, REAPER_STOP_TIMEOUT_S)
            # Usage events still being sent: they need Redis, closed last.
            if usage_publisher is not None:
                await usage_publisher.aclose(usage.drain_timeout_s)
            # Background last_used_at writes first: they need the pool closed just below.
            await authenticator.aclose()
            # Close every pooled connection, so Postgres isn't left with idle sessions.
            await db_engine.dispose()
        finally:
            # Redis last, and whatever failed above: the two pools are independent.
            try:
                await redis_client.aclose()
            finally:
                # Sends the spans still buffered. In a thread: it blocks, and a collector
                # that is down would hold the event loop for its whole timeout.
                if tracer_provider is not None:
                    await asyncio.to_thread(tracer_provider.shutdown)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the app. Tests pass their own ``Settings``; production uses the environment."""
    settings = settings or get_settings()
    configure_logging(settings.log)
    show_docs = settings.env != "prod"

    app = FastAPI(
        title="LLM Reliability Gateway",
        version=__version__,
        lifespan=lifespan,
        # No 307 from /v1/chat/completions/ to /v1/chat/completions: an API should not
        # bounce a POST (and its body) to another URL. A wrong path is simply a 404.
        redirect_slashes=False,
        docs_url="/docs" if show_docs else None,
        redoc_url=None,
        openapi_url="/openapi.json" if show_docs else None,
    )
    app.state.settings = settings
    app.state.clock = SYSTEM_CLOCK  # tests override get_clock instead
    app.state.metrics = GatewayMetrics()
    app.state.draining = False  # set by the server once it has been told to stop
    register_exception_handlers(app)
    app.include_router(health.router)
    app.include_router(metrics.router)
    # Every /v1 route needs an API key; the health probes and metrics don't, so neither
    # an orchestrator nor Prometheus needs a secret.
    authenticated = [Depends(authenticate)]
    app.include_router(chat.router, dependencies=authenticated)
    app.include_router(models.router, dependencies=authenticated)
    app.include_router(usage.router, dependencies=authenticated)
    app.include_router(admin.router, dependencies=authenticated)
    # One limiter for the app's life, in app.state so tests can watch it.
    overload = settings.overload
    app.state.admission = AdmissionLimiter(
        overload.max_in_flight, max_queue=overload.max_queue, max_wait_s=overload.max_wait_s
    )
    # The last middleware added runs first: request context, then load shedding, then
    # the body limit, then the app. Both refusals sit inside the request context, so a
    # 503 or 413 still carries a request id and gets an access-log line. Shedding comes
    # before the body limit: a refused request shouldn't cost even a header check.
    app.add_middleware(BodySizeLimitMiddleware, max_bytes=settings.limits.max_body_bytes)
    app.add_middleware(
        LoadSheddingMiddleware, limiter=app.state.admission, retry_after_s=overload.retry_after_s
    )
    app.add_middleware(RequestContextMiddleware)
    # Outside all of them, so even a shed request has a trace id in its log line.
    tracing = settings.tracing
    app.state.tracer_provider = None
    app.state.tracer = NoOpTracer()
    if tracing.enabled:
        provider = create_tracer_provider(tracing, env=settings.env)
        instrument_app(app, provider)
        app.state.tracer_provider = provider
        app.state.tracer = provider.get_tracer(TRACER_NAME, __version__)
    return app


app = create_app()
