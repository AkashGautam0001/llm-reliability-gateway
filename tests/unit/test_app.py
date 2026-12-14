import httpx2
import pytest
from fastapi import FastAPI

from gateway import __version__
from gateway.main import create_app
from gateway.settings import Settings


def test_app_keeps_the_settings_it_was_given(app: FastAPI, settings: Settings) -> None:
    assert app.state.settings is settings
    assert app.version == __version__


def test_create_app_without_settings_reads_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GATEWAY_ENV", "test")

    app = create_app()

    assert app.state.settings.env == "test"


async def test_docs_are_served_outside_prod(client: httpx2.AsyncClient) -> None:
    assert (await client.get("/docs")).status_code == 200
    assert (await client.get("/openapi.json")).status_code == 200


class TestProd:
    @pytest.fixture
    def settings(self) -> Settings:
        return Settings(_env_file=None, env="prod", auth={"key_pepper": "p" * 32})

    async def test_docs_are_hidden(self, client: httpx2.AsyncClient) -> None:
        assert (await client.get("/docs")).status_code == 404
        assert (await client.get("/openapi.json")).status_code == 404

    async def test_healthz_still_works(self, client: httpx2.AsyncClient) -> None:
        assert (await client.get("/healthz")).status_code == 200
