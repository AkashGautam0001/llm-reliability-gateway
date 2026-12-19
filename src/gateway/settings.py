"""Environment-driven configuration, validated once at startup."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AnyHttpUrl, BaseModel, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

Environment = Literal["dev", "test", "prod"]
LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]


class ServerSettings(BaseModel):
    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)


class LogSettings(BaseModel):
    level: LogLevel = "INFO"
    json_output: bool = True


class TracingSettings(BaseModel):
    """OpenTelemetry traces, sent to a collector (or Jaeger) over OTLP/HTTP. Off by
    default: without a collector there is nowhere to send them."""

    enabled: bool = False
    endpoint: AnyHttpUrl = AnyHttpUrl("http://127.0.0.1:4318/v1/traces")
    service_name: str = Field(default="llm-gateway", min_length=1)
    # The share of traces kept, 0 to 1. A request that arrives as part of a caller's
    # trace follows the caller's decision instead.
    sample_ratio: float = Field(default=1.0, ge=0, le=1)
    # How long one export may take. Shutdown waits for the last one.
    export_timeout_s: float = Field(default=5.0, gt=0)


class LimitsSettings(BaseModel):
    """Defensive caps on what one request may ask for. Checked before any work is done."""

    # Base64 images make bodies big: 4 MiB fits a few photos but not an abuse-sized upload.
    max_body_bytes: int = Field(default=4 * 1024 * 1024, ge=1)
    max_messages: int = Field(default=256, ge=1)
    # Characters of text across all messages (and tool-call arguments), not tokens:
    # counting is free and needs no tokenizer. 400k characters is roughly 100k tokens.
    max_content_chars: int = Field(default=400_000, ge=1)
    max_output_tokens: int = Field(default=16_384, ge=1)


class OverloadSettings(BaseModel):
    """Load shedding: how many requests the gateway works on at once, and what waits.

    Past ``max_in_flight``, up to ``max_queue`` requests wait at most ``max_wait_s`` for
    a slot; the rest get an immediate 503 ``overloaded`` with ``Retry-After``.
    """

    max_in_flight: int = Field(default=512, ge=1)
    max_queue: int = Field(default=64, ge=0)
    max_wait_s: float = Field(default=0.1, ge=0)
    retry_after_s: float = Field(default=1.0, ge=0)


class DeadlineSettings(BaseModel):
    """How long one request may take in total, across every attempt and fallback."""

    # Used when the client sends no X-Request-Deadline. Generous, because one long
    # non-streamed answer can legitimately take a minute.
    default_s: float = Field(default=60.0, gt=0)
    # A client asking for more is capped here, so no request ties up a connection,
    # a bulkhead slot and a budget reservation forever.
    max_s: float = Field(default=300.0, gt=0)

    @model_validator(mode="after")
    def _default_within_max(self) -> "DeadlineSettings":
        if self.default_s > self.max_s:
            msg = f"deadline.default_s ({self.default_s}) must not exceed max_s ({self.max_s})"
            raise ValueError(msg)
        return self


class HttpClientSettings(BaseModel):
    """The one outbound HTTP client shared by every provider adapter."""

    max_connections: int = Field(default=200, ge=1)
    max_keepalive_connections: int = Field(default=50, ge=0)
    keepalive_expiry_s: float = Field(default=30.0, gt=0)
    connect_timeout_s: float = Field(default=5.0, gt=0)


class ProviderSettings(BaseModel):
    base_url: AnyHttpUrl
    api_key: SecretStr | None = None
    # How long to wait for the response (or, when streaming, for each next chunk).
    timeout_s: float = Field(default=30.0, gt=0)


# One subclass per provider so each carries its own default URL. Setting only
# GATEWAY_OPENAI__API_KEY then keeps the default base_url instead of losing it.
class OpenAISettings(ProviderSettings):
    base_url: AnyHttpUrl = AnyHttpUrl("https://api.openai.com/v1")
    # Optional: bill usage to a specific organization or project of the account.
    organization: str | None = None
    project: str | None = None


class AnthropicSettings(ProviderSettings):
    base_url: AnyHttpUrl = AnyHttpUrl("https://api.anthropic.com/v1")
    # The API version we were written against (sent as `anthropic-version`). Anthropic
    # changes behaviour only under a new version, so pinning it keeps responses stable.
    version: str = "2023-06-01"
    # Anthropic requires max_tokens; OpenAI clients often leave it out.
    default_max_tokens: int = Field(default=4096, ge=1)


class MockProviderSettings(ProviderSettings):
    base_url: AnyHttpUrl = AnyHttpUrl("http://127.0.0.1:9000/v1")


def _scheme(dsn: SecretStr) -> str:
    return dsn.get_secret_value().partition("://")[0]


class DatabaseSettings(BaseModel):
    """PostgreSQL: tenants, keys, budgets and usage. The DSN holds a password, so it is
    a ``SecretStr`` and never shows up in logs or reprs."""

    dsn: SecretStr = SecretStr("postgresql+asyncpg://gateway:gateway@127.0.0.1:5432/gateway")
    # Connections kept open, and how many more may be opened under a burst.
    pool_size: int = Field(default=10, ge=1)
    max_overflow: int = Field(default=10, ge=0)
    # How long a request waits for a free connection before failing.
    pool_timeout_s: float = Field(default=5.0, gt=0)

    @model_validator(mode="after")
    def _async_driver(self) -> "DatabaseSettings":
        # The engine is async, so the sync psycopg driver would block the event loop.
        if _scheme(self.dsn) != "postgresql+asyncpg":
            msg = "database.dsn must start with postgresql+asyncpg://"
            raise ValueError(msg)
        return self


class RedisSettings(BaseModel):
    """Redis: rate limits, cache and the usage stream."""

    dsn: SecretStr = SecretStr("redis://127.0.0.1:6379/0")
    # Connections kept in the pool, shared by every request.
    max_connections: int = Field(default=100, ge=1)
    # How long a request waits for a free connection before failing.
    pool_timeout_s: float = Field(default=1.0, gt=0)
    # Redis answers in well under a millisecond, and it sits on the hot path: a slow
    # Redis must fail fast so the caller can degrade, not hold every request hostage.
    connect_timeout_s: float = Field(default=1.0, gt=0)
    socket_timeout_s: float = Field(default=0.5, gt=0)

    @model_validator(mode="after")
    def _redis_scheme(self) -> "RedisSettings":
        if _scheme(self.dsn) not in {"redis", "rediss"}:
            msg = "redis.dsn must start with redis:// or rediss://"
            raise ValueError(msg)
        return self


class RateLimitSettings(BaseModel):
    """Per-key rate limits, shared by every instance through Redis.

    A key allows ``rpm`` requests at once, then refills at ``rpm`` per minute. Its own
    limit (``gateway keys create --rpm``) wins; ``default_rpm`` is for keys without one.

    Tokens per minute work the same way, counted in model tokens: each request reserves
    its prompt plus its ``max_tokens`` (``reply_tokens`` when it sets none), and the
    reservation is settled to the provider's count afterwards. Every key gets
    ``default_tpm``; ``tpm_enabled`` turns the token limit off on its own.

    If Redis fails, each instance limits on its own, in memory, at ``local_share`` of
    every limit, until Redis answers again (checked every ``redis_retry_s``).
    """

    enabled: bool = True
    default_rpm: int = Field(default=600, ge=1)
    tpm_enabled: bool = True
    default_tpm: int = Field(default=200_000, ge=1)
    reply_tokens: int = Field(default=1024, ge=1)
    local_share: float = Field(default=0.25, gt=0, le=1)
    redis_retry_s: float = Field(default=5.0, gt=0)


class BudgetSettings(BaseModel):
    """Spending budgets (set with ``gateway budgets set``), enforced through Redis.

    Each request on a budget reserves its worst-case cost before the call and settles
    to its real cost after. A reservation never settled (its gateway crashed) counts as
    abandoned after the request's deadline plus ``reservation_margin_s``; a reaper on
    each instance looks every ``reaper_interval_s`` and releases those, ``reaper_batch``
    per Redis call. Only one instance reaps at a time.

    If Redis is down, requests on a budget are refused (503 ``budget_unavailable``):
    budgets fail closed. Keys without a budget never touch these counters.
    """

    enabled: bool = True
    reservation_margin_s: float = Field(default=60.0, gt=0)
    reaper_interval_s: float = Field(default=10.0, gt=0)
    reaper_batch: int = Field(default=100, ge=1)


class CacheSettings(BaseModel):
    """The response cache, in Redis. Which aliases are cached, and for how long, is in
    the routing config (``cache``); this turns the whole cache on or off.

    If Redis is down, requests go upstream as if nothing were cached: the cache fails open.
    """

    enabled: bool = True


class IdempotencySettings(BaseModel):
    """``Idempotency-Key`` on chat requests, recorded in Redis.

    A finished request's answer is kept ``ttl_s`` (24 h): retries within it get that
    answer back. A running request's claim lasts until its deadline plus
    ``claim_margin_s``, so a crashed gateway can't hold a key for the whole day. If
    Redis is down, requests with a key are refused (503): they fail closed.
    """

    enabled: bool = True
    ttl_s: int = Field(default=24 * 3600, ge=60)
    claim_margin_s: float = Field(default=30.0, gt=0)


class UsageWorkerSettings(BaseModel):
    """The usage writer (``gateway worker usage``): moves the stream into PostgreSQL.

    Workers share the consumer group ``group``, so several can run: each entry goes to
    one of them. Each reads up to ``batch`` entries at a time, waiting up to ``block_s``
    for new ones (also how long a stop can take). An entry delivered to a worker that
    hasn't acknowledged it within ``claim_idle_s`` (it died, or lost its database) is
    taken over by another. ``consumer`` names this worker in the group; by default, its
    host name, so a restarted container picks up its own unfinished entries at once.

    An entry that can't be read as a usage event, or that the table refuses, is moved
    to ``dead_letter_stream`` rather than blocking the ones behind it.

    The worker also keeps ``usage_daily`` up to date (see ``gateway.usage.rollup``).
    """

    group: str = Field(default="usage-writer", min_length=1)
    consumer: str | None = Field(default=None, min_length=1)
    # At most 1000: one INSERT carries every row, and PostgreSQL takes 32,767 parameters.
    batch: int = Field(default=500, ge=1, le=1000)
    block_s: float = Field(default=2.0, gt=0, le=60)
    claim_idle_s: float = Field(default=60.0, gt=0)
    dead_letter_stream: str = Field(default="usage:events:dead", min_length=1)
    # After a failed round (Redis or PostgreSQL down), wait this long before the next.
    retry_s: float = Field(default=2.0, gt=0)
    # Daily rollups: every rollup_interval_s, today (UTC) and the rollup_lookback_days
    # before it are summed again from the events, so events written late still count.
    rollup_interval_s: float = Field(default=60.0, gt=0)
    rollup_lookback_days: int = Field(default=1, ge=0, le=31)


class UsageSettings(BaseModel):
    """The usage pipeline's first half: one event per chat request, appended to a Redis
    stream off the hot path. A worker moves the stream into PostgreSQL.

    The stream is capped at about ``max_len`` entries (``XADD MAXLEN ~``): if the worker
    falls that far behind, the oldest events are trimmed rather than Redis running out of
    memory. At most ``max_pending`` events wait to be sent at once; past that, new ones
    are dropped and logged, so a slow Redis can't grow the gateway's memory. On shutdown,
    events still being sent get ``drain_timeout_s`` to finish.

    If Redis is down, events are lost and logged; requests are never failed for it.
    """

    enabled: bool = True
    stream: str = Field(default="usage:events", min_length=1)
    max_len: int = Field(default=1_000_000, ge=1000)
    max_pending: int = Field(default=10_000, ge=1)
    drain_timeout_s: float = Field(default=5.0, gt=0)
    worker: UsageWorkerSettings = UsageWorkerSettings()


class ShutdownSettings(BaseModel):
    """Stopping on SIGTERM without cutting requests off (see ``gateway.server``).

    The orchestrator's own grace period must cover both, plus about 25 s to clean up.
    """

    # How long to keep serving with /readyz failing, for the load balancer to notice. At
    # least its probe interval times the failures it needs; 0 without a load balancer.
    readiness_delay_s: float = Field(default=5.0, ge=0)
    # Then, how long requests in flight may take to finish. Whole seconds.
    drain_timeout_s: int = Field(default=60, ge=1)


class ReadinessSettings(BaseModel):
    """The ``/readyz`` probe: each dependency check must answer within ``timeout_s``.

    Kept below the orchestrator's own probe timeout, so a hung dependency shows up
    as a clear "failed" in the body rather than as a probe that timed out.
    """

    timeout_s: float = Field(default=2.0, gt=0)


# Lets dev and tests run with no setup. Prod refuses to start with it.
DEV_KEY_PEPPER = "dev-only-pepper-do-not-use-in-prod"


class AuthSettings(BaseModel):
    # The server-side secret every API key hash is keyed with (HMAC-SHA256). It lives in
    # the environment, never in the database, so a stolen database alone can't be used
    # to check guessed keys. Changing it invalidates every key issued so far.
    key_pepper: SecretStr = SecretStr(DEV_KEY_PEPPER)
    # Key rows are cached in memory this long, so most requests skip the database. It is
    # also how long a revoked key may keep working on an instance that cached it.
    cache_ttl_s: float = Field(default=30.0, gt=0)
    # Caps the cache's memory however many distinct keys are presented.
    cache_max_keys: int = Field(default=10_000, ge=1)
    # last_used_at is written at most once per key per this interval: it says whether a
    # key is still in use, not how often, and a write per request would load the database.
    last_used_interval_s: float = Field(default=60.0, gt=0)


class Settings(BaseSettings):
    """All gateway settings. Env vars use the ``GATEWAY_`` prefix and ``__`` for nesting.

    Example: ``GATEWAY_OPENAI__API_KEY=sk-...`` sets ``settings.openai.api_key``.
    """

    model_config = SettingsConfigDict(
        env_prefix="GATEWAY_",
        env_nested_delimiter="__",
        env_file=".env",
        env_file_encoding="utf-8",
        # `KEY=` (as in .env.example) means "not set", so the default applies.
        env_ignore_empty=True,
        extra="forbid",
        frozen=True,
        # Pydantic puts the rejected input in its error message, and here that can be
        # an API key or a DSN with its password. The field path is enough to fix it.
        hide_input_in_errors=True,
    )

    env: Environment = "dev"
    server: ServerSettings = ServerSettings()
    log: LogSettings = LogSettings()
    tracing: TracingSettings = TracingSettings()
    limits: LimitsSettings = LimitsSettings()
    overload: OverloadSettings = OverloadSettings()
    deadline: DeadlineSettings = DeadlineSettings()
    http: HttpClientSettings = HttpClientSettings()
    # Relative paths are resolved from the working directory (/app in the container).
    routing_config: Path = Path("config/routing.yaml")
    pricing_config: Path = Path("config/pricing.yaml")
    openai: OpenAISettings = OpenAISettings()
    anthropic: AnthropicSettings = AnthropicSettings()
    mock: MockProviderSettings = MockProviderSettings()
    database: DatabaseSettings = DatabaseSettings()
    redis: RedisSettings = RedisSettings()
    readiness: ReadinessSettings = ReadinessSettings()
    shutdown: ShutdownSettings = ShutdownSettings()
    rate_limit: RateLimitSettings = RateLimitSettings()
    budgets: BudgetSettings = BudgetSettings()
    cache: CacheSettings = CacheSettings()
    idempotency: IdempotencySettings = IdempotencySettings()
    usage: UsageSettings = UsageSettings()
    auth: AuthSettings = AuthSettings()

    @model_validator(mode="after")
    def _prod_requires_json_logs(self) -> "Settings":
        if self.env == "prod" and not self.log.json_output:
            msg = "log.json_output must be true when env is 'prod'"
            raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def _prod_requires_a_real_pepper(self) -> "Settings":
        if self.env != "prod":
            return self
        pepper = self.auth.key_pepper.get_secret_value()
        if pepper == DEV_KEY_PEPPER:
            msg = "auth.key_pepper must be set in prod (the dev default is public)"
            raise ValueError(msg)
        if len(pepper) < 32:
            msg = "auth.key_pepper must be at least 32 characters in prod"
            raise ValueError(msg)
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load and validate settings once; later calls return the same object."""
    return Settings()
