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
    )

    env: Environment = "dev"
    server: ServerSettings = ServerSettings()
    log: LogSettings = LogSettings()
    limits: LimitsSettings = LimitsSettings()
    overload: OverloadSettings = OverloadSettings()
    deadline: DeadlineSettings = DeadlineSettings()
    http: HttpClientSettings = HttpClientSettings()
    # Relative paths are resolved from the working directory (/app in the container).
    routing_config: Path = Path("config/routing.yaml")
    openai: OpenAISettings = OpenAISettings()
    anthropic: AnthropicSettings = AnthropicSettings()
    mock: MockProviderSettings = MockProviderSettings()

    @model_validator(mode="after")
    def _prod_requires_json_logs(self) -> "Settings":
        if self.env == "prod" and not self.log.json_output:
            msg = "log.json_output must be true when env is 'prod'"
            raise ValueError(msg)
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load and validate settings once; later calls return the same object."""
    return Settings()
