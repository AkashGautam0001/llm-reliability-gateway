from fastapi.testclient import TestClient

from gateway import __version__
from gateway.main import create_app
from gateway.settings import Settings


def make_client(**overrides: object) -> TestClient:
    settings = Settings(_env_file=None, **overrides)  # type: ignore[arg-type]
    return TestClient(create_app(settings))


def test_healthz_returns_ok() -> None:
    with make_client() as client:
        response = client.get("/healthz")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_app_keeps_the_settings_it_was_given() -> None:
    settings = Settings(_env_file=None, env="test")

    app = create_app(settings)

    assert app.state.settings is settings
    assert app.version == __version__


def test_docs_are_served_outside_prod() -> None:
    with make_client(env="dev") as client:
        assert client.get("/docs").status_code == 200
        assert client.get("/openapi.json").status_code == 200


def test_docs_are_hidden_in_prod() -> None:
    with make_client(env="prod") as client:
        assert client.get("/docs").status_code == 404
        assert client.get("/openapi.json").status_code == 404
        assert client.get("/healthz").status_code == 200
