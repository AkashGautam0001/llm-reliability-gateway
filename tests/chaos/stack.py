"""The stack the chaos suite breaks, and the clients that watch it.

Two gateways in front of two mock providers, with PostgreSQL, Redis and a usage worker:
the project's own compose file with a few changes (``compose.yml`` here). Provider faults
are set through the mocks' admin API; infrastructure faults are ``docker compose`` stopping,
pausing and killing containers.
"""

import asyncio
import json
import math
import subprocess
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Final

import httpx2

ROOT: Final = Path(__file__).parents[2]
CONFIG_DIR: Final = Path(__file__).parent / ".run" / "config"
GATEWAY, GATEWAY_B = "http://127.0.0.1:18000", "http://127.0.0.1:18001"
PRIMARY, BACKUP = "http://127.0.0.1:19101", "http://127.0.0.1:19102"
URL: Final = "/v1/chat/completions"
CHAT: Final[dict[str, Any]] = {
    "model": "chat",
    "messages": [{"role": "user", "content": "Tell me"}],
}
STREAM: Final[dict[str, Any]] = {**CHAT, "stream": True}

# --- the config the gateways run with ------------------------------------------------------------

TTFT_S, TOTAL_S = 1.0, 2.0
TIMEOUTS = {"connect_s": 1.0, "ttft_s": TTFT_S, "idle_s": 1.0, "total_s": TOTAL_S}
COOLDOWN_S = 3.0
# Allowed on top of an expected time: Docker's port proxy, a busy CI runner.
SLACK_S = 1.0


def candidates(*providers: str, **timeouts: float) -> dict[str, Any]:
    limits = {**TIMEOUTS, **timeouts}
    return {
        "candidates": [
            {"provider": provider, "model": "mock-small", "timeouts": limits}
            for provider in providers
        ]
    }


def routing(version: int, **sections: Mapping[str, Any]) -> dict[str, Any]:
    """The suite's routing config. ``sections`` are merged over its own, per section."""
    spec = {"mock-small": {"capabilities": ["streaming"], "context_window": 1_000_000}}
    base: dict[str, dict[str, Any]] = {
        "aliases": {
            "chat": candidates("mock", "openai"),  # the primary, then the backup
            "solo": candidates("mock"),  # what "chat" would be without a fallback
            "other": candidates("openai"),  # never touches the primary
            "cached": candidates("mock", "openai"),
        },
        "models": {"mock": spec, "openai": spec},
        "cache": {"cached": {"enabled": True, "ttl_s": 600}},
        "retry": {
            "max_attempts": 3,
            "base_s": 0.05,
            "cap_s": 1.5,  # also the longest Retry-After worth waiting for
            "budget_ratio": 0.1,
            "budget_floor": 10,
            # Breakers and retry budgets start afresh when their section changes, so each
            # version differs a little: no test inherits the last one's open breaker.
            "budget_window_s": 10 + version / 1e6,
        },
        "breaker": {
            "window": 10,
            "min_calls": 5,
            "failure_rate": 0.5,
            "cooldown_s": COOLDOWN_S + version / 1e6,
            "half_open_probes": 2,
        },
    }
    for name, section in sections.items():
        base[name] = {**base.get(name, {}), **section}
    return {"version": version, **base}


# USD per million tokens, the same for both, so a fallback costs what the primary does.
PRICE = {"effective_from": "2026-01-01T00:00:00Z", "input_per_mtok": 1, "output_per_mtok": 10}
PRICING = {
    "version": 1,
    "prices": {"mock": {"mock-small": [PRICE]}, "openai": {"mock-small": [PRICE]}},
}


# --- docker compose ------------------------------------------------------------------------------


class ComposeError(Exception):
    pass


class Stack:
    """The running stack. Blocking calls: from a test with traffic running, use
    ``asyncio.to_thread``."""

    def __init__(self) -> None:
        self._version = 0
        self.admin_key = ""

    def compose(self, *args: str, timeout_s: float = 120) -> str:
        files = ("-f", "docker-compose.yml", "-f", "tests/chaos/compose.yml")
        result = subprocess.run(  # noqa: S603  # fixed program, our own arguments
            ["docker", "compose", "-p", "llm-gateway-chaos", *files, *args],  # noqa: S607
            cwd=ROOT,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
            check=False,
        )
        if result.returncode:
            raise ComposeError(f"docker compose {' '.join(args)}:\n{result.stderr[-4000:]}")
        return result.stdout

    def up(self) -> None:
        self._write(routing(1))
        services = ("gateway", "gateway-b", "usage-worker")
        self.compose("up", "--build", "--wait", "--wait-timeout", "180", *services, timeout_s=900)
        self.admin_key = self.new_key(admin=True)

    def down(self) -> None:
        self.compose("down", "--volumes", "--remove-orphans", "--timeout", "5")

    def logs(self, service: str) -> str:
        return self.compose("logs", "--no-color", "--no-log-prefix", service)

    def sql(self, query: str) -> str:
        psql = ("psql", "-U", "gateway", "-d", "gateway", "-tAc", query)
        return self.compose("exec", "-T", "postgres", *psql).strip()

    def redis(self, *command: str) -> str:
        return self.compose("exec", "-T", "redis", "redis-cli", *command).strip()

    def gateway_rss_mb(self) -> float:
        """The gateway process's own memory, without the page cache."""
        status = self.compose("exec", "-T", "gateway", "cat", "/proc/1/status")
        [line] = [line for line in status.splitlines() if line.startswith("VmRSS:")]
        return int(line.split()[1]) / 1024

    # --- keys --------------------------------------------------------------------------------

    def new_tenant(self) -> str:
        name = f"chaos-{uuid.uuid4().hex[:8]}"
        self._gateway_cli("tenants", "create", name)
        return name

    def new_key(
        self,
        tenant: str | None = None,
        *,
        admin: bool = False,
        rpm: int | None = None,
        daily_usd: str | None = None,
    ) -> str:
        """A key for every alias. ``daily_usd`` caps what its whole tenant may spend."""
        tenant = tenant or self.new_tenant()
        if daily_usd is not None:
            budget = ("--period", "daily", "--limit-usd", daily_usd)
            self._gateway_cli("budgets", "set", "--tenant", tenant, *budget)
        options = ["--all-aliases", *(["--admin"] if admin else [])]
        if rpm is not None:
            options += ["--rpm", str(rpm)]
        created = self._gateway_cli("keys", "create", "--tenant", tenant, "--name", "k", *options)
        return created.strip()

    def _gateway_cli(self, *args: str) -> str:
        return self.compose("exec", "-T", "gateway", "gateway", *args)

    # --- config ------------------------------------------------------------------------------

    def write_routing(self, text: str) -> None:
        (CONFIG_DIR / "routing.yaml").write_text(text, encoding="utf-8")

    def _write(self, config: dict[str, Any]) -> None:
        # Inside the repo, not a temp directory: the container's user must be able to read it.
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        self.write_routing(json.dumps(config))  # JSON is YAML
        (CONFIG_DIR / "pricing.yaml").write_text(json.dumps(PRICING), encoding="utf-8")
        self._version = config["version"]

    def reload(self, url: str) -> httpx2.Response:
        headers = {"Authorization": f"Bearer {self.admin_key}"}
        return httpx2.post(f"{url}/v1/admin/config/reload", headers=headers, timeout=10)

    def configure(self, **sections: Mapping[str, Any]) -> int:
        """Switch both gateways to ``routing(**sections)``, with fresh breakers and retry
        budgets. Returns the new version."""
        self._write(routing(self._version + 1, **sections))
        for url in (GATEWAY, GATEWAY_B):
            response = self.reload(url)
            if response.status_code != 200:
                raise ComposeError(f"reload failed: {response.text}")
        return self._version


# --- the mock providers --------------------------------------------------------------------------


class Mock:
    """One mock provider's admin API."""

    def __init__(self, url: str) -> None:
        self._client = httpx2.Client(base_url=url, timeout=10)

    def scenario(self, name: str) -> None:
        self._client.post("/_mock/scenario", json={"name": name}).raise_for_status()

    def faults(self, **config: Any) -> None:
        self._client.put("/_mock/faults", json=config).raise_for_status()

    def stats(self) -> dict[str, int]:
        stats: dict[str, int] = self._client.get("/_mock/stats").raise_for_status().json()
        return stats

    def reset(self) -> None:
        self._client.delete("/_mock/scenario").raise_for_status()
        self._client.delete("/_mock/stats").raise_for_status()

    def close(self) -> None:
        self._client.close()


# --- clients -------------------------------------------------------------------------------------


class Outcome:
    """What a client saw: the response, its whole body, and how long it took."""

    def __init__(self, response: httpx2.Response, elapsed_s: float) -> None:
        self.status = response.status_code
        self.headers = response.headers
        self.text = response.text
        self.elapsed_s = round(elapsed_s, 4)

    @property
    def served_by(self) -> str | None:
        return self.headers.get("x-gateway-provider") if self.status == 200 else None

    @property
    def attempts(self) -> int:
        return int(self.headers.get("x-attempts", 0))

    @property
    def error_code(self) -> str | None:
        return None if self.status == 200 else json.loads(self.text)["error"]["code"]

    def events(self) -> list[str]:
        lines = self.text.splitlines()
        return [line.removeprefix("data: ") for line in lines if line.startswith("data: ")]


class Caller:
    """An application calling one gateway with one key."""

    def __init__(self, client: httpx2.AsyncClient, url: str, key: str) -> None:
        self._client = client
        self.url = url
        self.key = key
        self.headers = {"Authorization": f"Bearer {key}"}

    async def __call__(self, body: dict[str, Any] = CHAT, **headers: str) -> Outcome:
        """Send one request. ``headers``: ``idempotency_key="x"`` is ``Idempotency-Key: x``."""
        extra = {name.replace("_", "-"): value for name, value in headers.items()}
        started = time.perf_counter()
        response = await self._client.post(
            f"{self.url}{URL}", json=body, headers={**self.headers, **extra}
        )
        return Outcome(response, time.perf_counter() - started)

    async def many(self, count: int, body: dict[str, Any] = CHAT) -> list[Outcome]:
        """``count`` requests at once."""
        return await asyncio.gather(*(self(body) for _ in range(count)))

    async def at_rate(
        self, per_second: float, duration_s: float, body: dict[str, Any] = CHAT
    ) -> list[Outcome]:
        """Requests at a constant rate, whether or not earlier ones have been answered:
        a slow gateway gets no relief, as with real traffic."""
        loop = asyncio.get_running_loop()
        start = loop.time()
        tasks = []
        for number in range(int(per_second * duration_s)):
            await asyncio.sleep(start + number / per_second - loop.time())
            tasks.append(asyncio.create_task(self(body)))
        return await asyncio.gather(*tasks)

    async def metric(self, name: str, **labels: str) -> float:
        """The value of one series on the gateway's ``/metrics``; 0 if it isn't there."""
        text = (await self._client.get(f"{self.url}/metrics")).text
        wanted = {f'{key}="{value}"' for key, value in labels.items()}
        for line in text.splitlines():
            series, _, value = line.rpartition(" ")
            base, _, inner = series.partition("{")
            if base == name and wanted <= set(inner.rstrip("}").split(",")):
                return float(value)
        return 0.0


async def eventually(
    check: Callable[[], Awaitable[bool]], *, within_s: float, every_s: float = 0.2
) -> float:
    """Wait until ``check`` is true. Returns how long it took; fails after ``within_s``."""
    started = time.monotonic()
    while not await check():
        waited = time.monotonic() - started
        assert waited < within_s, f"still not true after {waited:.1f} s"
        await asyncio.sleep(every_s)
    return round(time.monotonic() - started, 2)


def percentile(values: Sequence[float], percent: float) -> float:
    """Nearest rank: always a value that was measured."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(percent / 100 * len(ordered)) - 1)]


def latency_ms(outcomes: Sequence[Outcome]) -> dict[str, float]:
    times = [outcome.elapsed_s * 1000 for outcome in outcomes]
    return {
        "p50": round(percentile(times, 50), 1),
        "p95": round(percentile(times, 95), 1),
        "max": round(max(times), 1),
    }


def success_rate(outcomes: Sequence[Outcome]) -> float:
    return round(sum(outcome.status == 200 for outcome in outcomes) / len(outcomes), 4)
