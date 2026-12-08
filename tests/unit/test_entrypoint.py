from typing import Any

import pytest
import uvicorn
from fastapi import FastAPI

from gateway.__main__ import main


def test_main_runs_uvicorn_with_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[Any, dict[str, Any]]] = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: calls.append((app, kwargs)))
    monkeypatch.setenv("GATEWAY_SERVER__HOST", "127.0.0.2")
    monkeypatch.setenv("GATEWAY_SERVER__PORT", "9123")
    monkeypatch.setenv("GATEWAY_LOG__LEVEL", "WARNING")

    main()

    [(app, kwargs)] = calls
    assert isinstance(app, FastAPI)
    assert kwargs == {
        "host": "127.0.0.2",
        "port": 9123,
        "log_level": "warning",
        "log_config": None,
        "access_log": False,
    }
