"""The routing config: the shipped file, every validation rule, and the YAML loader."""

import copy
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pydantic
import pytest

from gateway.routing import (
    CacheConfig,
    Capability,
    ModelSpec,
    RoutingConfig,
    RoutingConfigError,
    Strategy,
    load_routing_config,
    parse_routing_config,
)

SHIPPED = Path(__file__).parents[2] / "config" / "routing.yaml"
KNOWN = {"mock", "openai"}


def valid() -> dict[str, Any]:
    """A small valid config; each test breaks one thing in a copy."""
    return {
        "version": 3,
        "aliases": {
            "fast": {
                "candidates": [
                    {"provider": "mock", "model": "small"},
                    {"provider": "openai", "model": "gpt-4o-mini"},
                ]
            },
            "smart": {
                "strategy": "weighted_failover",
                "candidates": [
                    {"provider": "openai", "model": "gpt-4o", "weight": 9},
                    {"provider": "mock", "model": "large", "weight": 1},
                ],
            },
        },
        "models": {
            "mock": {
                "small": {"capabilities": ["streaming"], "context_window": 8000},
                "large": {"capabilities": ["streaming", "vision"], "context_window": 32000},
            },
            "openai": {
                "gpt-4o-mini": {"capabilities": ["tools", "json_mode"], "context_window": 128000},
                "gpt-4o": {"capabilities": ["tools", "json_mode"], "context_window": 128000},
            },
        },
        "cache": {"fast": {"enabled": True, "ttl_s": 60}},
    }


def problems(data: dict[str, Any], known: set[str] | None = KNOWN) -> str:
    with pytest.raises(RoutingConfigError) as exc_info:
        parse_routing_config(data, known_providers=known)
    return str(exc_info.value)


# --- the shipped config and defaults -------------------------------------------------------


def test_shipped_config_is_valid() -> None:
    config = load_routing_config(SHIPPED, known_providers={"mock"})

    assert {"fast", "smart"} <= set(config.aliases)
    assert config.aliases["smart"].strategy is Strategy.WEIGHTED_FAILOVER


def test_valid_config_and_defaults() -> None:
    config = parse_routing_config(valid(), known_providers=KNOWN)

    fast = config.aliases["fast"]
    assert fast.strategy is Strategy.FAILOVER
    assert [c.provider for c in fast.candidates] == ["mock", "openai"]
    assert fast.candidates[0].weight == 1
    assert fast.candidates[0].timeouts.total_s == 30.0
    assert config.retry.max_attempts == 3
    assert config.breaker.window == 20
    assert config.cache_for("fast") == CacheConfig(enabled=True, ttl_s=60)
    assert config.cache_for("smart").enabled is False


def test_config_is_immutable() -> None:
    config = parse_routing_config(valid())

    with pytest.raises(pydantic.ValidationError):
        config.version = 4  # type: ignore[misc]


def test_provider_check_is_skipped_without_known_providers() -> None:
    data = valid()
    data["aliases"]["fast"]["candidates"][0]["provider"] = "someday"
    data["models"]["someday"] = {"small": {"context_window": 1000}}

    assert parse_routing_config(data, known_providers=None).version == 3


# --- every rule ----------------------------------------------------------------------------

Edit = Callable[[dict[str, Any]], None]


def set_in(path: str, value: Any) -> Edit:
    """An edit that sets ``value`` at a dotted path (list indexes as numbers)."""

    def edit(data: dict[str, Any]) -> None:
        *parents, last = path.split(".")
        node: Any = data
        for part in parents:
            node = node[int(part)] if isinstance(node, list) else node[part]
        if isinstance(node, list):
            node[int(last)] = value
        else:
            node[last] = value

    return edit


def delete(path: str) -> Edit:
    def edit(data: dict[str, Any]) -> None:
        *parents, last = path.split(".")
        node: Any = data
        for part in parents:
            node = node[part]
        del node[last]

    return edit


RULES: dict[str, tuple[Edit, str]] = {
    "unknown-provider": (
        set_in("aliases.fast.candidates.1.provider", "opnai"),
        "aliases.fast.candidates.1.provider: unknown provider 'opnai' (known: mock, openai)",
    ),
    "no-aliases": (set_in("aliases", {}), "aliases: Dictionary should have at least 1 item"),
    "no-candidates": (
        set_in("aliases.fast.candidates", []),
        "aliases.fast.candidates: List should have at least 1 item",
    ),
    "bad-alias-name": (
        set_in("aliases.Fast Model", valid()["aliases"]["fast"]),
        "aliases.Fast Model.[key]: String should match pattern",
    ),
    "duplicate-candidate": (
        set_in("aliases.fast.candidates.1", {"provider": "mock", "model": "small"}),
        "aliases.fast: duplicate candidates: mock/small",
    ),
    "weight-under-failover": (
        set_in("aliases.fast.candidates.0.weight", 5),
        "aliases.fast: candidates [0] set a weight, which strategy 'failover' ignores",
    ),
    "all-weights-zero": (
        set_in(
            "aliases.smart.candidates",
            [{"provider": "openai", "model": "a", "weight": 0}],
        ),
        "aliases.smart: weighted_failover needs at least one candidate with weight > 0",
    ),
    "negative-weight": (
        set_in("aliases.smart.candidates.1.weight", -1),
        "aliases.smart.candidates.1.weight: Input should be greater than or equal to 0",
    ),
    "unknown-strategy": (
        set_in("aliases.fast.strategy", "round_robin"),
        "aliases.fast.strategy: Input should be 'failover' or 'weighted_failover'",
    ),
    "ttft-longer-than-total": (
        set_in("aliases.fast.candidates.0.timeouts", {"ttft_s": 40, "total_s": 30}),
        "aliases.fast.candidates.0.timeouts: ttft_s (40.0) is longer than total_s (30.0)",
    ),
    "zero-timeout": (
        set_in("aliases.fast.candidates.0.timeouts", {"connect_s": 0}),
        "aliases.fast.candidates.0.timeouts.connect_s: Input should be greater than 0",
    ),
    "cache-for-unknown-alias": (
        set_in("cache.fsat", {"enabled": True}),
        "cache settings for unknown aliases: fsat",
    ),
    "retry-cap-below-base": (
        set_in("retry", {"base_s": 2, "cap_s": 1}),
        "retry: cap_s (1.0) is smaller than base_s (2.0)",
    ),
    "retry-zero-attempts": (
        set_in("retry", {"max_attempts": 0}),
        "retry.max_attempts: Input should be greater than or equal to 1",
    ),
    "retry-budget-over-1": (
        set_in("retry", {"budget_ratio": 1.5}),
        "retry.budget_ratio: Input should be less than or equal to 1",
    ),
    "retry-budget-negative-floor": (
        set_in("retry", {"budget_floor": -1}),
        "retry.budget_floor: Input should be greater than or equal to 0",
    ),
    "retry-budget-zero-window": (
        set_in("retry", {"budget_window_s": 0}),
        "retry.budget_window_s: Input should be greater than 0",
    ),
    "breaker-min-calls-over-window": (
        set_in("breaker", {"window": 5, "min_calls": 10}),
        "breaker: min_calls (10) is larger than window (5)",
    ),
    "breaker-zero-failure-rate": (
        set_in("breaker", {"failure_rate": 0}),
        "breaker.failure_rate: Input should be greater than 0",
    ),
    "bulkhead-for-unknown-provider": (
        set_in("bulkhead", {"providers": {"opnai": 4}}),
        "bulkhead.providers: unknown providers ['opnai'] (known: mock, openai)",
    ),
    "bulkhead-of-zero": (
        set_in("bulkhead", {"providers": {"mock": 0}}),
        "bulkhead.providers.mock: Input should be greater than or equal to 1",
    ),
    "typo-in-key": (
        set_in("aliases.fast.candidtes", []),
        "aliases.fast.candidtes: Extra inputs are not permitted",
    ),
    "model-without-spec": (
        delete("models.mock.small"),
        "(top level): no capabilities declared for mock/small (alias 'fast')",
    ),
    "spec-for-unknown-provider": (
        set_in("models.opnai", {}),
        "models: unknown providers ['opnai'] (known: mock, openai)",
    ),
    "unknown-capability": (
        set_in("models.mock.small.capabilities", ["streaming", "telepathy"]),
        "models.mock.small.capabilities: unknown capabilities ['telepathy'] "
        "(known: json_mode, streaming, tools, vision)",
    ),
    "capabilities-not-a-list": (
        set_in("models.mock.small.capabilities", "tools"),
        "models.mock.small.capabilities: must be a list of capability names",
    ),
    "missing-context-window": (
        set_in("models.mock.small", {"capabilities": []}),
        "models.mock.small.context_window: Field required",
    ),
    "zero-context-window": (
        set_in("models.mock.small.context_window", 0),
        "models.mock.small.context_window: Input should be greater than or equal to 1",
    ),
    "missing-version": (delete("version"), "version: Field required"),
    "quoted-number": (set_in("version", "3"), "version: Input should be a valid integer"),
}


@pytest.mark.parametrize(("edit", "expected"), RULES.values(), ids=RULES.keys())
def test_rule(edit: Edit, expected: str) -> None:
    data = copy.deepcopy(valid())
    edit(data)

    message = problems(data)

    assert message.startswith("invalid routing config (1 problem):\n")
    assert expected in message


def test_every_problem_is_reported_at_once() -> None:
    data = valid()
    data["version"] = 0
    data["aliases"]["fast"]["candidates"][0]["provider"] = "nope"
    data["retry"] = {"max_attempts": 99}

    message = problems(data)

    assert message.startswith("invalid routing config (3 problems):")
    assert "version:" in message
    assert "aliases.fast.candidates.0.provider:" in message
    assert "retry.max_attempts:" in message


def test_model_specs() -> None:
    config = parse_routing_config(valid(), known_providers=KNOWN)

    large = config.models["mock"]["large"]
    assert large.capabilities == Capability.STREAMING | Capability.VISION
    assert large.context_window == 32000
    assert config.spec(config.aliases["fast"].candidates[0]).context_window == 8000
    # Built in Python rather than from YAML: a Capability value is taken as it is.
    assert (
        ModelSpec(capabilities=Capability.TOOLS, context_window=1).capabilities is Capability.TOOLS
    )
    assert ModelSpec(context_window=1).capabilities == Capability(0)


def test_default_weight_is_fine_under_weighted() -> None:
    data = valid()
    data["aliases"]["smart"]["candidates"] = [
        {"provider": "openai", "model": "gpt-4o"},
        {"provider": "mock", "model": "large"},
    ]

    config = parse_routing_config(data, known_providers=KNOWN)

    assert [c.weight for c in config.aliases["smart"].candidates] == [1, 1]


# --- the YAML loader -------------------------------------------------------------------------


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "routing.yaml"
    path.write_text(text, encoding="utf-8")
    return path


MINIMAL = """\
version: 1
aliases:
  fast:
    candidates:
      - { provider: mock, model: small }
models:
  mock:
    small: { context_window: 8000 }
"""


def test_loads_yaml(tmp_path: Path) -> None:
    config = load_routing_config(write(tmp_path, MINIMAL), known_providers={"mock"})

    assert isinstance(config, RoutingConfig)
    assert config.aliases["fast"].candidates[0].model == "small"


def test_missing_file(tmp_path: Path) -> None:
    path = tmp_path / "nope.yaml"

    with pytest.raises(RoutingConfigError, match=r"cannot read routing config .*nope\.yaml"):
        load_routing_config(path)


def test_yaml_syntax_error_names_the_line(tmp_path: Path) -> None:
    path = write(tmp_path, "version: 1\naliases:\n  fast: [unclosed\n")

    with pytest.raises(RoutingConfigError, match=r"(?s)not valid YAML.*line \d+"):
        load_routing_config(path)


def test_duplicate_keys_are_rejected(tmp_path: Path) -> None:
    duplicate = "  fast:\n    candidates:\n      - { provider: mock, model: other }\n"
    text = MINIMAL.replace("models:", duplicate + "models:")

    with pytest.raises(RoutingConfigError, match="found duplicate key 'fast'"):
        load_routing_config(write(tmp_path, text))


@pytest.mark.parametrize("text", ["", "- just\n- a list\n", "42\n"], ids=["empty", "list", "int"])
def test_top_level_must_be_a_mapping(tmp_path: Path, text: str) -> None:
    with pytest.raises(RoutingConfigError, match="must be a mapping at the top level"):
        load_routing_config(write(tmp_path, text))


def test_python_tags_are_refused(tmp_path: Path) -> None:
    """Why safe loading: with yaml.load's full loader this tag would run a command."""
    text = 'version: !!python/object/apply:os.system ["echo pwned"]\naliases: {}\n'

    with pytest.raises(RoutingConfigError, match=r"(?s)not valid YAML.*python/object/apply"):
        load_routing_config(write(tmp_path, text))


def test_validation_errors_name_the_file(tmp_path: Path) -> None:
    path = write(tmp_path, MINIMAL.replace("provider: mock", "provider: ghost"))

    with pytest.raises(RoutingConfigError) as exc_info:
        load_routing_config(path, known_providers={"mock"})

    message = str(exc_info.value)
    assert message.startswith(f"{path}: invalid routing config (1 problem):")
    assert "unknown provider 'ghost'" in message
