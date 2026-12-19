"""The router: alias → ordered candidates, per strategy."""

import math
import random
import re
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx2
import pytest
from fastapi import FastAPI
from pydantic import AnyHttpUrl

from gateway.core.errors import ModelNotFoundError, NoCapableCandidateError
from gateway.domain import ChatRequest, ImagePart, Message, Role, TextPart, ToolSpec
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


ALL = ["streaming", "tools", "json_mode", "vision"]


def router_for(
    aliases: dict[str, Any], seed: int = 1, models: dict[str, Any] | None = None
) -> Router:
    """A router over ``aliases``. Unless ``models`` is given, every candidate's model can
    do everything, with a huge context window: tests of ordering don't care."""
    if models is None:
        models = {}
        for alias in aliases.values():
            for c in alias["candidates"]:
                spec = {"capabilities": ALL, "context_window": 1_000_000}
                models.setdefault(c["provider"], {})[c["model"]] = spec
    config = parse_routing_config({"version": 1, "aliases": aliases, "models": models})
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
    config = router_for({"s": weighted(1, 1)}).config

    picks = {Router(config).candidates("s", REQUEST)[0].model for _ in range(200)}

    assert picks == {"m0", "m1"}


# --- capability filtering --------------------------------------------------------------------

TOOLS_REQUEST = ChatRequest(
    model="any", messages=REQUEST.messages, tools=(ToolSpec(name="weather"),)
)
IMAGE_REQUEST = ChatRequest(
    model="any",
    messages=(Message(role=Role.USER, content=(ImagePart("https://x/cat.png"),)),),
)
TOOLS_AND_IMAGE = ChatRequest(
    model="any", messages=IMAGE_REQUEST.messages, tools=TOOLS_REQUEST.tools
)


def spec(*capabilities: str, window: int = 100_000) -> dict[str, Any]:
    return {"capabilities": list(capabilities), "context_window": window}


def capability_router(strategy: dict[str, Any] | None = None) -> Router:
    """`a` (text only, small), `b` (tools), `c` (tools + vision), in that order."""
    candidates = [{"provider": "p", "model": m} for m in "abc"]
    alias = {"candidates": candidates, **(strategy or {})}
    models = {"p": {"a": spec(window=100), "b": spec("tools"), "c": spec("tools", "vision")}}
    return router_for({"s": alias}, models=models)


def test_candidates_that_lack_a_capability_are_dropped_in_order() -> None:
    router = capability_router()

    assert names(router.candidates("s", REQUEST)) == ["a", "b", "c"]
    assert names(router.candidates("s", TOOLS_REQUEST)) == ["b", "c"]
    assert names(router.candidates("s", IMAGE_REQUEST)) == ["c"]


def test_the_weighted_pick_is_made_among_capable_candidates_only() -> None:
    weights = [
        {"provider": "p", "model": m, "weight": w} for m, w in zip("abc", [90, 9, 1], strict=True)
    ]
    router = capability_router({"strategy": "weighted_failover", "candidates": weights})

    firsts = Counter(router.candidates("s", TOOLS_REQUEST)[0].model for _ in range(2000))

    assert set(firsts) == {"b", "c"}  # never `a`, however heavy
    assert firsts["b"] > firsts["c"]  # 9 : 1 between the capable ones


def test_capable_candidates_all_weighted_zero_keep_the_listed_order() -> None:
    weights = [
        {"provider": "p", "model": m, "weight": w} for m, w in zip("abc", [1, 0, 0], strict=True)
    ]
    router = capability_router({"strategy": "weighted_failover", "candidates": weights})

    assert names(router.candidates("s", TOOLS_REQUEST)) == ["b", "c"]


def test_streaming_requires_the_streaming_capability() -> None:
    models = {"p": {"a": spec(), "b": spec("streaming")}}
    router = router_for(
        {"s": {"candidates": [{"provider": "p", "model": m} for m in "ab"]}}, models=models
    )

    assert names(router.candidates("s", REQUEST)) == ["a", "b"]
    assert names(router.candidates("s", REQUEST, streaming=True)) == ["b"]


def test_a_context_window_too_small_drops_the_candidate() -> None:
    router = capability_router()
    long = ChatRequest(model="any", messages=REQUEST.messages, max_tokens=500)  # > a's 100

    assert names(router.candidates("s", long)) == ["b", "c"]


@pytest.mark.parametrize(
    ("models", "request_", "needs"),
    [
        ({"a": spec()}, IMAGE_REQUEST, "vision"),
        ({"a": spec("vision")}, TOOLS_REQUEST, "tools"),
        # Every candidate has tools, so only vision is reported as missing.
        ({"a": spec("tools"), "b": spec("tools", "streaming")}, TOOLS_AND_IMAGE, "vision"),
        (
            {"a": spec(), "b": spec("tools", window=10)},
            ChatRequest(
                model="any", messages=REQUEST.messages, tools=TOOLS_REQUEST.tools, max_tokens=50
            ),
            "tools, a context window of at least ~53 tokens",
        ),
    ],
    ids=["one-missing", "other-missing", "only-what-is-missing", "capability-and-size"],
)
def test_no_capable_candidate(models: dict[str, Any], request_: ChatRequest, needs: str) -> None:
    candidates = [{"provider": "p", "model": m} for m in models]
    router = router_for({"s": {"candidates": candidates}}, models={"p": models})

    with pytest.raises(NoCapableCandidateError) as exc_info:
        router.candidates("s", request_)

    assert exc_info.value.message == (
        f"No model behind 's' can serve this request. It needs: {needs}."
    )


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
        f"      - {{ provider: {provider}, model: tiny }}\n"
        f"models:\n  {provider}:\n    tiny: {{ context_window: 1000 }}\n",
        encoding="utf-8",
    )
    return path


async def test_startup_loads_the_configured_file(tmp_path: Path) -> None:
    app = create_app(Settings(_env_file=None, env="test", routing_config=config_file(tmp_path)))

    async with app.router.lifespan_context(app):
        router: Router = app.state.config_manager.current.router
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
        manager = app.state.config_manager
        router = Router(manager.current.router.config, rng=random.Random(3))
        manager.current = replace(manager.current, router=router)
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
