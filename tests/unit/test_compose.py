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

    assert depends_on == {
        "migrate": {"condition": "service_completed_successfully"},
        "redis": {"condition": "service_healthy"},
        "mock-a": {"condition": "service_healthy"},
        "mock-b": {"condition": "service_healthy"},
    }


def test_migrations_run_once_before_the_gateway(services: dict[str, Any]) -> None:
    migrate = services["migrate"]

    assert migrate["image"] == services["gateway"]["image"]
    assert migrate["command"] == ["python", "-m", "gateway.db.migrate"]
    assert migrate["restart"] == "no", "a one-shot job must not be restarted after it exits"
    assert migrate["depends_on"] == {"postgres": {"condition": "service_healthy"}}
    db = "GATEWAY_DATABASE__DSN"
    assert migrate["environment"][db] == services["gateway"]["environment"][db]


def test_gateway_reaches_datastores_by_service_name(services: dict[str, Any]) -> None:
    env = services["gateway"]["environment"]

    assert "@postgres:5432/" in env["GATEWAY_DATABASE__DSN"]
    assert env["GATEWAY_REDIS__DSN"].startswith("redis://redis:6379/")


def test_the_usage_worker_runs_the_gateway_image_against_the_same_datastores(
    services: dict[str, Any],
) -> None:
    worker, gateway = services["usage-worker"], services["gateway"]

    assert worker["image"] == gateway["image"]
    assert worker["command"] == ["gateway", "worker", "usage"]
    for name in ("GATEWAY_ENV", "GATEWAY_DATABASE__DSN", "GATEWAY_REDIS__DSN"):
        assert worker["environment"][name] == gateway["environment"][name]
    assert worker["depends_on"] == {
        "migrate": {"condition": "service_completed_successfully"},
        "redis": {"condition": "service_healthy"},
    }
    assert worker["restart"] == "unless-stopped"  # from the hardening anchor
