"""The observability config: the dashboard asks only for metrics the gateway exports, so
renaming a metric can't silently leave a panel empty."""

import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml

from gateway.telemetry.metrics import GatewayMetrics
from gateway.usage import PublisherStats

ROOT = Path(__file__).parents[2]
OBSERVABILITY = ROOT / "observability"
UI_SERVICES = ("prometheus", "grafana", "jaeger")


def load(path: Path) -> Any:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def services() -> dict[str, Any]:
    compose: dict[str, Any] = load(ROOT / "docker-compose.yml")
    return compose["services"]


@pytest.fixture(scope="module")
def dashboard() -> dict[str, Any]:
    path = OBSERVABILITY / "grafana" / "dashboards" / "gateway.json"
    parsed: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return parsed


def exported() -> dict[str, set[str]]:
    """Every series name the gateway can export, with its labels."""
    metrics = GatewayMetrics()
    # Families that appear only with something to report.
    metrics._state.usage = PublisherStats()
    metrics._state.usage_lag_s = 0.0
    labels = {
        "gateway_circuit_state": {"provider", "model"},
        "gateway_inflight_requests": {"provider"},
        "gateway_usage_events_total": {"outcome"},
        "gateway_usage_pipeline_lag_seconds": set[str](),
    }
    for metric in vars(metrics).values():
        if (names := getattr(metric, "_labelnames", None)) is None:
            continue
        [family] = metric.describe()
        if family.type == "counter":
            labels[f"{family.name}_total"] = set(names)
        else:
            labels[f"{family.name}_bucket"] = {*names, "le"}
    return labels


def expressions(dashboard: dict[str, Any]) -> Iterator[tuple[str, str]]:
    for panel in dashboard["panels"]:
        for target in panel.get("targets", []):
            yield panel["title"], target["expr"]


def test_every_panel_asks_for_metrics_and_labels_that_exist(dashboard: dict[str, Any]) -> None:
    known = exported()
    asked: set[str] = set()
    for title, expr in expressions(dashboard):
        names = re.findall(r"gateway_\w+", expr)
        assert names, f"{title} shows no gateway metric"
        for name, selector in re.findall(r"(gateway_\w+)(?:\{(.*?)\})?", expr):
            assert name in known, f"{title} asks for {name}, which is not exported"
            used = set(re.findall(r"(\w+)\s*(?:=~|!=|=)", selector))
            assert used <= known[name], f"{title} filters {name} on {used - known[name]}"
        for group in re.findall(r"by \((.*?)\)", expr):
            labels = {label.strip() for label in group.split(",")}
            assert any(labels <= known[name] for name in names), f"{title} groups by {labels}"
        asked.update(names)

    # What the dashboard leaves out, on purpose: metrics for alerts, not charts.
    assert set(known) - asked == {"gateway_config_reloads_total", "gateway_usage_events_total"}


def test_every_panel_uses_the_provisioned_datasource(dashboard: dict[str, Any]) -> None:
    provisioned = load(OBSERVABILITY / "grafana/provisioning/datasources/datasources.yml")
    uids = {source["uid"] for source in provisioned["datasources"]}

    used = {p["datasource"]["uid"] for p in dashboard["panels"] if p["type"] != "row"}

    assert used == uids == {"prometheus"}


def test_prometheus_scrapes_the_gateway_service(services: dict[str, Any]) -> None:
    [job] = load(OBSERVABILITY / "prometheus.yml")["scrape_configs"]

    [target] = job["static_configs"][0]["targets"]
    host, port = target.split(":")
    assert host in services
    assert f"{port}:{port}" in services[host]["ports"]


def test_the_gateway_sends_its_traces_to_jaeger(services: dict[str, Any]) -> None:
    env = services["gateway"]["environment"]

    assert env["GATEWAY_TRACING__ENABLED"] == "true"
    assert env["GATEWAY_TRACING__ENDPOINT"] == "http://jaeger:4318/v1/traces"


@pytest.mark.parametrize("name", UI_SERVICES)
def test_the_uis_listen_on_localhost_only_and_are_pinned(
    services: dict[str, Any], name: str
) -> None:
    service = services[name]

    assert all(port.startswith("127.0.0.1:") for port in service["ports"])
    assert re.search(r":v?\d+\.\d+\.\d+$", service["image"])


def test_the_gateway_does_not_wait_for_them(services: dict[str, Any]) -> None:
    assert not set(services["gateway"]["depends_on"]) & set(UI_SERVICES)


def test_everything_mounted_is_in_the_repository(services: dict[str, Any]) -> None:
    sources = [
        volume.split(":")[0]
        for name in UI_SERVICES
        for volume in services[name].get("volumes", [])
        if volume.startswith("./")
    ]

    assert len(sources) == 4
    assert all((ROOT / source).exists() for source in sources)
