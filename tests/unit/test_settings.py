from pathlib import Path

import pytest
from pydantic import ValidationError

from gateway.settings import DEV_KEY_PEPPER, Settings, get_settings


def load() -> Settings:
    return Settings(_env_file=None)


def test_defaults() -> None:
    settings = load()

    assert settings.env == "dev"
    assert settings.server.host == "127.0.0.1"
    assert settings.server.port == 8000
    assert settings.log.level == "INFO"
    assert settings.log.json_output is True
    assert str(settings.openai.base_url) == "https://api.openai.com/v1"
    assert settings.openai.api_key is None


def test_env_overrides_nested_values(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GATEWAY_ENV", "test")
    monkeypatch.setenv("GATEWAY_SERVER__PORT", "9090")
    monkeypatch.setenv("GATEWAY_LOG__LEVEL", "DEBUG")
    monkeypatch.setenv("GATEWAY_MOCK__BASE_URL", "http://mock:9000/v1")

    settings = load()

    assert settings.env == "test"
    assert settings.server.port == 9090
    assert settings.log.level == "DEBUG"
    assert str(settings.mock.base_url) == "http://mock:9000/v1"


def test_api_key_is_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GATEWAY_OPENAI__API_KEY", "sk-planted-secret")

    settings = load()

    assert settings.openai.api_key is not None
    assert settings.openai.api_key.get_secret_value() == "sk-planted-secret"
    assert "sk-planted-secret" not in repr(settings)
    assert "sk-planted-secret" not in str(settings.openai.api_key)
    assert str(settings.openai.base_url) == "https://api.openai.com/v1"


def test_env_file_is_read(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("GATEWAY_SERVER__PORT=7070\n", encoding="utf-8")

    settings = Settings(_env_file=env_file)

    assert settings.server.port == 7070


def test_env_example_works_as_a_dot_env() -> None:
    """`cp .env.example .env` must start: its blank `KEY=` lines mean "not set", so no
    provider gets an empty API key."""
    example = Path(__file__).parents[2] / ".env.example"

    settings = Settings(_env_file=example)

    assert settings.openai.api_key is None
    assert settings.anthropic.api_key is None


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("GATEWAY_SERVER__PORT", "not-a-number"),
        ("GATEWAY_SERVER__PORT", "70000"),
        ("GATEWAY_ENV", "staging"),
        ("GATEWAY_LOG__LEVEL", "LOUD"),
        ("GATEWAY_OPENAI__BASE_URL", "not a url"),
        ("GATEWAY_OPENAI__TIMEOUT_S", "0"),
    ],
)
def test_bad_value_fails_with_field_name(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.setenv(name, value)

    with pytest.raises(ValidationError) as exc_info:
        load()

    field_path = name.removeprefix("GATEWAY_").lower().replace("__", ".")
    assert field_path in str(exc_info.value)


def test_prod_rejects_text_logs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GATEWAY_ENV", "prod")
    monkeypatch.setenv("GATEWAY_AUTH__KEY_PEPPER", "p" * 32)
    monkeypatch.setenv("GATEWAY_LOG__JSON_OUTPUT", "false")

    with pytest.raises(ValidationError, match="json_output must be true"):
        load()


def test_settings_are_immutable() -> None:
    settings = load()

    with pytest.raises(ValidationError):
        settings.env = "prod"  # type: ignore[misc]


def test_get_settings_is_cached() -> None:
    assert get_settings() is get_settings()


def test_deadline_defaults_and_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    assert (load().deadline.default_s, load().deadline.max_s) == (60, 300)
    monkeypatch.setenv("GATEWAY_DEADLINE__DEFAULT_S", "20")
    monkeypatch.setenv("GATEWAY_DEADLINE__MAX_S", "90")
    assert (load().deadline.default_s, load().deadline.max_s) == (20, 90)


@pytest.mark.parametrize(
    ("name", "value"), [("GATEWAY_DEADLINE__DEFAULT_S", "0"), ("GATEWAY_DEADLINE__MAX_S", "-1")]
)
def test_deadline_must_be_positive(monkeypatch: pytest.MonkeyPatch, name: str, value: str) -> None:
    monkeypatch.setenv(name, value)
    with pytest.raises(ValidationError):
        load()


def test_default_deadline_may_not_exceed_the_max(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GATEWAY_DEADLINE__DEFAULT_S", "120")
    monkeypatch.setenv("GATEWAY_DEADLINE__MAX_S", "60")
    with pytest.raises(ValidationError, match="must not exceed max_s"):
        load()


def test_datastore_dsns_default_to_local_compose() -> None:
    settings = load()

    assert settings.database.dsn.get_secret_value().startswith("postgresql+asyncpg://")
    assert settings.redis.dsn.get_secret_value() == "redis://127.0.0.1:6379/0"


def test_redis_fails_fast_by_default() -> None:
    redis = load().redis

    assert redis.socket_timeout_s <= 1
    assert redis.connect_timeout_s <= 1
    assert redis.pool_timeout_s <= 1


def test_redis_pool_and_readiness_come_from_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GATEWAY_REDIS__MAX_CONNECTIONS", "20")
    monkeypatch.setenv("GATEWAY_REDIS__SOCKET_TIMEOUT_S", "0.2")
    monkeypatch.setenv("GATEWAY_READINESS__TIMEOUT_S", "1.5")

    settings = load()

    assert settings.redis.max_connections == 20
    assert settings.redis.socket_timeout_s == 0.2
    assert settings.readiness.timeout_s == 1.5


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("GATEWAY_REDIS__MAX_CONNECTIONS", "0"),
        ("GATEWAY_REDIS__SOCKET_TIMEOUT_S", "0"),
        ("GATEWAY_READINESS__TIMEOUT_S", "-1"),
    ],
)
def test_redis_and_readiness_reject_nonsense(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.setenv(name, value)

    with pytest.raises(ValidationError):
        load()


def test_datastore_dsns_are_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GATEWAY_DATABASE__DSN", "postgresql+asyncpg://u:pg-planted@db/gw")
    monkeypatch.setenv("GATEWAY_REDIS__DSN", "rediss://:redis-planted@cache:6380/1")

    settings = load()

    assert settings.database.dsn.get_secret_value() == "postgresql+asyncpg://u:pg-planted@db/gw"
    assert settings.redis.dsn.get_secret_value() == "rediss://:redis-planted@cache:6380/1"
    assert "pg-planted" not in repr(settings)
    assert "redis-planted" not in repr(settings)


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("GATEWAY_DATABASE__DSN", "postgresql://u:p@db/gw", "postgresql\\+asyncpg://"),
        ("GATEWAY_DATABASE__DSN", "mysql://u:p@db/gw", "postgresql\\+asyncpg://"),
        ("GATEWAY_REDIS__DSN", "http://u:p@cache:6379", "redis:// or rediss://"),
    ],
)
def test_datastore_dsn_scheme_is_checked_without_echoing_it(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str, message: str
) -> None:
    monkeypatch.setenv(name, value)

    with pytest.raises(ValidationError, match=message) as exc_info:
        load()

    assert ":p@" not in str(exc_info.value)


def test_key_pepper_is_secret_with_a_dev_default(monkeypatch: pytest.MonkeyPatch) -> None:
    assert load().auth.key_pepper.get_secret_value() == DEV_KEY_PEPPER

    monkeypatch.setenv("GATEWAY_AUTH__KEY_PEPPER", "pepper-planted-" + "x" * 32)
    settings = load()

    assert settings.auth.key_pepper.get_secret_value().startswith("pepper-planted-")
    assert "pepper-planted" not in repr(settings)


@pytest.mark.parametrize(
    ("pepper", "message"),
    [
        (None, "must be set in prod"),
        (DEV_KEY_PEPPER, "must be set in prod"),
        ("short", "at least 32 characters"),
    ],
)
def test_prod_requires_a_real_pepper(
    monkeypatch: pytest.MonkeyPatch, pepper: str | None, message: str
) -> None:
    monkeypatch.setenv("GATEWAY_ENV", "prod")
    if pepper is not None:
        monkeypatch.setenv("GATEWAY_AUTH__KEY_PEPPER", pepper)

    with pytest.raises(ValidationError, match=message) as exc_info:
        load()

    assert "short" not in str(exc_info.value)


def test_prod_accepts_a_long_random_pepper(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GATEWAY_ENV", "prod")
    monkeypatch.setenv("GATEWAY_AUTH__KEY_PEPPER", "q" * 32)

    assert load().auth.key_pepper.get_secret_value() == "q" * 32
