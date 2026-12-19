"""Fixtures of the chaos suite, and the results file it writes.

    uv run pytest tests/chaos --chaos --no-cov                  # all of it
    uv run pytest tests/chaos --chaos --no-cov -m "not slow"    # what CI runs

Each test is one scenario (``@pytest.mark.scenario``). It asserts what must hold, and puts
what it measured in ``evidence``. Everything goes to ``chaos-results.json`` (or
``--chaos-results``), failures included.
"""

import json
import os
import platform
import subprocess
from collections.abc import AsyncIterator, Callable, Generator, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx2
import pytest

from tests.chaos.stack import BACKUP, GATEWAY, PRIMARY, ROOT, Caller, Mock, Stack
from tests.containers import require_docker

RESULTS = pytest.StashKey[list[dict[str, Any]]]()
EVIDENCE = pytest.StashKey[dict[str, Any]]()


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(
    item: pytest.Item,
) -> Generator[None, pytest.TestReport, pytest.TestReport]:
    report = yield
    marker = item.get_closest_marker("scenario")
    # The test itself, or a setup that failed and so never ran it.
    if marker is not None and (report.when == "call" or report.failed):
        number, name, expected = marker.args
        item.config.stash.setdefault(RESULTS, []).append(
            {
                "scenario": number,
                "name": name,
                "expected": expected,
                "test": item.name,
                "outcome": report.outcome,
                "duration_s": round(report.duration, 2),
                "evidence": item.stash.get(EVIDENCE, {}),
            }
        )
    return report


def _output_of(*command: str) -> str | None:
    try:
        result = subprocess.run(  # noqa: S603  # fixed programs
            command, cwd=ROOT, capture_output=True, text=True, check=True, timeout=30
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip()


@pytest.fixture(scope="session")
def results_file(request: pytest.FixtureRequest) -> Iterator[None]:
    started = datetime.now(UTC)
    yield
    results = request.config.stash.get(RESULTS, [])
    document = {
        "started_at": started.isoformat(timespec="seconds"),
        "finished_at": datetime.now(UTC).isoformat(timespec="seconds"),
        # What a number means depends on where it was measured.
        "environment": {
            "commit": _output_of("git", "rev-parse", "HEAD"),
            "uncommitted_changes": bool(_output_of("git", "status", "--porcelain")),
            "os": platform.platform(),
            "cpus": os.cpu_count(),
            "docker": _output_of("docker", "version", "--format", "{{.Server.Version}}"),
            "docker_resources": _output_of(
                "docker", "info", "--format", "{{.NCPU}} CPUs, {{.MemTotal}} bytes"
            ),
        },
        "passed": sum(result["outcome"] == "passed" for result in results),
        "failed": sum(result["outcome"] != "passed" for result in results),
        "results": sorted(results, key=lambda result: (result["scenario"], result["test"])),
    }
    path = Path(request.config.getoption("--chaos-results"))
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")


@pytest.fixture
def evidence(request: pytest.FixtureRequest) -> dict[str, Any]:
    """What the scenario measured: goes to the results file."""
    found: dict[str, Any] = request.node.stash.setdefault(EVIDENCE, {})
    return found


@pytest.fixture(scope="session")
def running_stack(results_file: None) -> Iterator[Stack]:
    require_docker("the chaos suite")
    stack = Stack()
    stack.down()  # left over from a run that was interrupted
    try:
        stack.up()
        yield stack
    finally:
        stack.down()


@pytest.fixture(scope="session")
def mocks(running_stack: Stack) -> Iterator[tuple[Mock, Mock]]:
    pair = Mock(PRIMARY), Mock(BACKUP)
    yield pair
    for mock in pair:
        mock.close()


@pytest.fixture
def stack(running_stack: Stack, mocks: tuple[Mock, Mock]) -> Stack:
    """The stack, healthy: no faults, closed breakers, full retry budgets."""
    for mock in mocks:
        mock.reset()
    running_stack.configure()
    return running_stack


@pytest.fixture
def primary(stack: Stack, mocks: tuple[Mock, Mock]) -> Mock:
    return mocks[0]


@pytest.fixture
def backup(stack: Stack, mocks: tuple[Mock, Mock]) -> Mock:
    return mocks[1]


@pytest.fixture
async def http() -> AsyncIterator[httpx2.AsyncClient]:
    limits = httpx2.Limits(max_connections=500, max_keepalive_connections=100)
    async with httpx2.AsyncClient(timeout=60, limits=limits) as client:
        yield client


@pytest.fixture
def caller(http: httpx2.AsyncClient) -> Callable[..., Caller]:
    def make(key: str, url: str = GATEWAY) -> Caller:
        return Caller(http, url, key)

    return make


@pytest.fixture
def ordinary(stack: Stack, caller: Callable[..., Caller]) -> Caller:
    """An ordinary application: a key with no limits of its own, calling the gateway."""
    return caller(stack.new_key())
