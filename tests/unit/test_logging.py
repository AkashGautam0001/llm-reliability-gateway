import json
import logging
from typing import Any

import pytest
import structlog

from gateway.core.logging import REDACTED, configure_logging, get_logger, redact_secrets
from gateway.settings import LogSettings


def redact(**event: Any) -> dict[str, Any]:
    return dict(redact_secrets(None, "info", event))


def output_lines(capsys: pytest.CaptureFixture[str]) -> list[str]:
    return [line for line in capsys.readouterr().out.splitlines() if line]


@pytest.mark.parametrize(
    "key", ["authorization", "Authorization", "api_key", "X-Api-Key", "cookie", "Set-Cookie"]
)
def test_sensitive_top_level_keys_are_redacted(key: str) -> None:
    assert redact(**{key: "sk-planted"})[key] == REDACTED


def test_nested_and_listed_secrets_are_redacted() -> None:
    event = redact(
        headers={"Authorization": "Bearer sk-planted", "accept": "application/json"},
        attempts=[{"api_key": "sk-planted", "status": 503}],
        pair=("keep", {"x-api-key": "sk-planted"}),
    )

    assert event["headers"] == {"Authorization": REDACTED, "accept": "application/json"}
    assert event["attempts"] == [{"api_key": REDACTED, "status": 503}]
    assert event["pair"] == ("keep", {"x-api-key": REDACTED})


def test_ordinary_values_are_untouched() -> None:
    assert redact(event="request", status=200, path="/healthz") == {
        "event": "request",
        "status": 200,
        "path": "/healthz",
    }


def test_json_output_is_one_json_object_per_line(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging(LogSettings(level="INFO", json_output=True))
    structlog.contextvars.bind_contextvars(request_id="abc123")

    get_logger("gateway.test").info("hello", api_key="sk-planted", n=1)
    structlog.contextvars.clear_contextvars()

    [line] = output_lines(capsys)
    record = json.loads(line)
    assert record["event"] == "hello"
    assert record["level"] == "info"
    assert record["logger"] == "gateway.test"
    assert record["request_id"] == "abc123"
    assert record["api_key"] == REDACTED
    assert record["n"] == 1
    assert "timestamp" in record
    assert "sk-planted" not in line


def test_level_filters_lower_records(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging(LogSettings(level="WARNING", json_output=True))

    get_logger("gateway.test").info("hidden")
    get_logger("gateway.test").warning("shown")

    assert [json.loads(line)["event"] for line in output_lines(capsys)] == ["shown"]


def test_stdlib_and_uvicorn_records_become_json(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging(LogSettings(level="INFO", json_output=True))

    logging.getLogger("uvicorn.error").info("Application startup complete.")
    logging.getLogger("some.library").warning("plain logging call")
    logging.getLogger("uvicorn.access").info("duplicate access line")

    records = [json.loads(line) for line in output_lines(capsys)]
    assert [(r["logger"], r["event"]) for r in records] == [
        ("uvicorn.error", "Application startup complete."),
        ("some.library", "plain logging call"),
    ]


def test_http_client_request_logs_are_dropped(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging(LogSettings(level="DEBUG", json_output=True))

    logging.getLogger("httpx2").info("HTTP Request: GET https://x/?token=sk-planted")
    logging.getLogger("httpcore").debug("send_request_headers.started")
    logging.getLogger("httpx").warning("kept")

    assert [json.loads(line)["event"] for line in output_lines(capsys)] == ["kept"]


def test_exceptions_are_rendered_as_structured_data(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging(LogSettings(level="INFO", json_output=True))

    try:
        raise ValueError("boom")
    except ValueError:
        get_logger("gateway.test").exception("failed")

    [record] = [json.loads(line) for line in output_lines(capsys)]
    assert record["exception"][0]["exc_type"] == "ValueError"
    assert record["exception"][0]["exc_value"] == "boom"


def test_console_output_when_json_is_off(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging(LogSettings(level="INFO", json_output=False))

    get_logger("gateway.test").info("hello", api_key="sk-planted")

    [line] = output_lines(capsys)
    assert "hello" in line
    assert "sk-planted" not in line
    with pytest.raises(json.JSONDecodeError):
        json.loads(line)
