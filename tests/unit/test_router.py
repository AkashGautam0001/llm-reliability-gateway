"""The router: alias → ordered candidates, per strategy."""

import math
import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

import httpx2
import pytest
from fastapi import FastAPI
from pydantic import AnyHttpUrl

from gateway.core.errors import ModelNotFoundError
from gateway.domain import ChatRequest, Message, Role, TextPart
from gateway.main import create_app
from gateway.routing import (
    STRATEGIES,
    Candidate,
    Router,
    RoutingConfigError,
    Strategy,
    parse_routing_config,
)
from gateway.settings import MockProviderSettings, Settings

REQUEST = ChatRequest(model="any", messages=(Message(role=Role.USER, content=(TextPart("hi"),)),))


def router_for(aliases: dict[str, Any], seed: int = 1) -> Router:
    config = parse_routing_config({"version": 1, "aliases": aliases})
    return Router(config, rng=random.Random(seed))


def names(candidates: list[Candidate]) -> list[str]:
    return [c.model for c in candidates]


def weighted(*weights: int) -> dict[str, Any]:
    return {
        "strategy": "weighted_failover",
        "candidates": [
            {"provider": "p", "model": f"m{i}", "weight": w} for i, w in enumerate(weights)
        ],
    }


# --- failover --------------------------------------------------------------------------------


def test_failover_keeps_the_listed_order() -> None:
    router = router_for(
        {"fast": {"candidates": [{"provider": p, "model": p} for p in ("a", "b", "c")]}}
    )

    for _ in range(20):
        assert names(router.candidates("fast", REQUEST)) == ["a", "b", "c"]


def test_every_strategy_has_an_ordering() -> None:
    assert set(STRATEGIES) == set(Strategy)


# --- weighted ------------------------------------------------------------------------------


def test_weighted_puts_the_rest_in_listed_order_after_the_pick() -> None:
    router = router_for({"smart": weighted(1, 1, 1, 1)})

    for _ in range(50):
        order = names(router.candidates("smart", REQUEST))
        first, rest = order[0], order[1:]
        assert sorted(order) == ["m0", "m1", "m2", "m3"]  # every candidate, once
        assert rest == [m for m in ["m0", "m1", "m2", "m3"] if m != first]


def test_zero_weight_is_never_first_but_still_a_fallback() -> None:
    router = router_for({"smart": weighted(0, 5, 0)})

    for _ in range(200):
        assert names(router.candidates("smart", REQUEST)) == ["m1", "m0", "m2"]


def test_same_seed_same_choices() -> None:
    first = [names(router_for({"s": weighted(1, 1, 1)}, seed=7).candidates("s", REQUEST))]
    again = [names(router_for({"s": weighted(1, 1, 1)}, seed=7).candidates("s", REQUEST))]

    assert first == again


@pytest.mark.parametrize("weights", [(90, 10), (50, 30, 20), (1, 1, 1, 1)])
def test_weighted_distribution_matches_the_weights(weights: tuple[int, ...]) -> None:
    """Statistical: each candidate goes first in proportion to its weight.

    Each count is binomial; we allow 5 standard deviations either side, so a correct
    implementation fails this with probability far below one in a million, while an
    off-by-a-few-percent bug (e.g. the 90/10 split coming out 85/15) still fails.
    """
    draws = 20_000
    router = router_for({"s": weighted(*weights)}, seed=12345)

    counts = Counter(router.candidates("s", REQUEST)[0].model for _ in range(draws))

    total = sum(weights)
    for i, weight in enumerate(weights):
        p = weight / total
        expected = draws * p
        tolerance = 5 * math.sqrt(draws * p * (1 - p))
        assert abs(counts[f"m{i}"] - expected) <= tolerance, (counts, weights)


def test_the_default_rng_works_too() -> None:
    config = parse_routing_config({"version": 1, "aliases": {"s": weighted(1, 1)}})

    picks = {Router(config).candidates("s", REQUEST)[0].model for _ in range(200)}

    assert picks == {"m0", "m1"}


# --- general -------------------------------------------------------------------------------


def test_unknown_alias() -> None:
    router = router_for({"fast": {"candidates": [{"provider": "p", "model": "m"}]}})

    with pytest.raises(ModelNotFoundError, match=re.escape("The model 'gpt-4' does not exist.")):
        router.candidates("gpt-4", REQUEST)


def test_alias_lookup_and_load_time() -> None:
    before = int(time.time())
    router = router_for({"fast": {"candidates": [{"provider": "p", "model": "m"}]}})

    assert router.alias("fast") is router.config.aliases["fast"]
    with pytest.raises(ModelNotFoundError, match=re.escape("The model 'slow' does not exist.")):
        router.alias("slow")
    assert before <= router.loaded_at <= int(time.time())


def test_the_returned_list_is_the_callers_to_change() -> None:
    router = router_for({"fast": {"candidates": [{"provider": "p", "model": "m"}]}})

    router.candidates("fast", REQUEST).clear()

    assert names(router.candidates("fast", REQUEST)) == ["m"]


def test_aliases() -> None:
    candidate = {"candidates": [{"provider": "p", "model": "m"}]}

    assert router_for({"smart": candidate, "fast": candidate}).aliases == ["fast", "smart"]


# --- wired into the app --------------------------------------------------------------------


def config_file(tmp_path: Path, provider: str = "mock") -> Path:
    path = tmp_path / "routing.yaml"
    path.write_text(
        f"version: 1\naliases:\n  fast:\n    candidates:\n"
        f"      - {{ provider: {provider}, model: tiny }}\n",
        encoding="utf-8",
    )
    return path


async def test_startup_loads_the_configured_file(tmp_path: Path) -> None:
    app = create_app(Settings(_env_file=None, env="test", routing_config=config_file(tmp_path)))

    async with app.router.lifespan_context(app):
        router: Router = app.state.router
        assert router.aliases == ["fast"]
        assert names(router.candidates("fast", REQUEST)) == ["tiny"]


@pytest.mark.parametrize(
    ("make_path", "message"),
    [
        (
            lambda tmp: config_file(tmp, provider="openai"),
            "unknown provider 'openai' (known: mock)",
        ),
        (lambda tmp: tmp / "missing.yaml", "cannot read routing config"),
    ],
    ids=["unknown-provider", "missing-file"],
)
async def test_startup_fails_on_a_bad_config(tmp_path: Path, make_path: Any, message: str) -> None:
    app = create_app(Settings(_env_file=None, env="test", routing_config=make_path(tmp_path)))

    with pytest.raises(RoutingConfigError, match=re.escape(message)):
        async with app.router.lifespan_context(app):
            pass  # pragma: no cover - startup must fail first


def test_config_path_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GATEWAY_ROUTING_CONFIG", "/etc/gateway/routing.yaml")

    assert Settings(_env_file=None).routing_config == Path("/etc/gateway/routing.yaml")


class TestThroughTheGateway:
    """The shipped config, end to end, against the live mock."""

    @pytest.fixture
    def settings(self, live_url: str) -> Settings:
        return Settings(
            _env_file=None,
            env="test",
            mock=MockProviderSettings(base_url=AnyHttpUrl(f"{live_url}/v1")),
        )

    async def test_unknown_model_is_a_404(self, client: httpx2.AsyncClient) -> None:
        response = await client.post(
            "/v1/chat/completions",
            json={"model": "gpt-4", "messages": [{"role": "user", "content": "hi"}]},
        )

        assert response.status_code == 404
        assert response.json()["error"]["code"] == "model_not_found"

    async def test_the_resolved_model_is_reported(
        self, app: FastAPI, client: httpx2.AsyncClient
    ) -> None:
        """`smart` is split 90/10 between mock-large and mock-small: both show up, and
        the body's `model` always matches the X-Gateway-Model header."""
        app.state.router = Router(app.state.router.config, rng=random.Random(3))
        seen: Counter[str] = Counter()

        for _ in range(40):
            response = await client.post(
                "/v1/chat/completions",
                json={"model": "smart", "messages": [{"role": "user", "content": "hi"}]},
            )
            model = response.headers["x-gateway-model"]
            assert response.json()["model"] == model
            seen[model] += 1

        assert set(seen) == {"mock-large", "mock-small"}
        assert seen["mock-large"] > seen["mock-small"]
