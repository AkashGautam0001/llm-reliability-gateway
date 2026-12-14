"""The compose file's startup wiring: the gateway starts only once its dependencies
report healthy, so it never boots against a database that isn't accepting connections."""

from pathlib import Path
from typing import Any

import pytest
import yaml

COMPOSE = Path(__file__).parents[2] / "docker-compose.yml"


@pytest.fixture(scope="module")
def services() -> dict[str, Any]:
    compose: dict[str, Any] = yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))
    return compose["services"]


@pytest.mark.parametrize("name", ["postgres", "redis"])
def test_datastore_has_healthcheck_and_volume(services: dict[str, Any], name: str) -> None:
    service = services[name]

    assert service["healthcheck"]["test"]
    assert service["volumes"], f"{name} would lose its data on restart"


@pytest.mark.parametrize("name", ["postgres", "redis"])
def test_datastore_ports_bind_to_localhost_only(services: dict[str, Any], name: str) -> None:
    for port in services[name]["ports"]:
        assert port.startswith("127.0.0.1:"), f"{name} is exposed beyond this machine"


def test_gateway_waits_for_healthy_dependencies(services: dict[str, Any]) -> None:
    depends_on = services["gateway"]["depends_on"]

    assert set(depends_on) == {"mock-a", "mock-b", "postgres", "redis"}
    assert all(dep["condition"] == "service_healthy" for dep in depends_on.values())


def test_gateway_reaches_datastores_by_service_name(services: dict[str, Any]) -> None:
    env = services["gateway"]["environment"]

    assert "@postgres:5432/" in env["GATEWAY_DATABASE__DSN"]
    assert env["GATEWAY_REDIS__DSN"].startswith("redis://redis:6379/")
