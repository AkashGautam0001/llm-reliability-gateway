import os
from collections.abc import Iterator
from pathlib import Path

import pytest
from pydantic import ValidationError

from gateway.settings import Settings, get_settings


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Isolate every test from the developer's shell and from the settings cache."""
    for name in list(os.environ):
        if name.startswith("GATEWAY_"):
            monkeypatch.delenv(name)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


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
    monkeypatch.setenv("GATEWAY_LOG__JSON_OUTPUT", "false")

    with pytest.raises(ValidationError, match="json_output must be true"):
        load()


def test_settings_are_immutable() -> None:
    settings = load()

    with pytest.raises(ValidationError):
        settings.env = "prod"  # type: ignore[misc]


def test_get_settings_is_cached() -> None:
    assert get_settings() is get_settings()
