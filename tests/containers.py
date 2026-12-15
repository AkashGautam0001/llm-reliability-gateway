"""Shared by the tests that run a real datastore in a throwaway container (Testcontainers).

They need Docker. Without it they are skipped locally, but fail in CI (where CI is set),
so a broken Docker setup there can never pass silently as "all skipped".
"""

import os

import pytest
from testcontainers.core.docker_client import DockerClient


def docker_available() -> bool:
    try:
        DockerClient().client.ping()
    except Exception:  # any failure to reach the daemon means "no Docker"
        return False
    return True


def require_docker(what: str) -> None:
    """Skip the calling fixture's tests without Docker, or fail them in CI."""
    if docker_available():
        return
    if os.environ.get("CI"):
        pytest.fail(f"Docker is required for {what} in CI")
    pytest.skip("Docker is not available")
