"""Replaying recorded provider responses through ``httpx2.MockTransport``: no network.

A fixture is a 2xx body (any JSON object), a recorded error
(``{"status", "headers", "body" | "text"}``), or a recorded stream: a ``.sse`` file holding
the raw ``text/event-stream`` body, byte for byte.
"""

import json
from pathlib import Path
from typing import Any

import httpx2

FIXTURES = Path(__file__).parent / "fixtures"


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


class Replay:
    """A transport handler that answers every request with one recorded response, and
    keeps the requests it received so tests can check what the adapter sent."""

    def __init__(self, path: Path) -> None:
        self.stream = path.read_bytes() if path.suffix == ".sse" else None
        self.recorded = None if self.stream is not None else load(path)
        self.requests: list[httpx2.Request] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        if self.stream is not None:
            return httpx2.Response(
                200, content=self.stream, headers={"content-type": "text/event-stream"}
            )
        if "status" not in self.recorded:
            return httpx2.Response(200, json=self.recorded)
        if "body" in self.recorded:
            content = json.dumps(self.recorded["body"]).encode()
        else:
            content = self.recorded["text"].encode()
        return httpx2.Response(
            self.recorded["status"], headers=self.recorded["headers"], content=content
        )

    def client(self) -> httpx2.AsyncClient:
        return httpx2.AsyncClient(transport=httpx2.MockTransport(self))

    @property
    def sent_json(self) -> Any:
        """The JSON body of the one request received."""
        (request,) = self.requests
        return json.loads(request.content)
