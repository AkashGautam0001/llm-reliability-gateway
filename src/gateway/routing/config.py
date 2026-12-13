"""The routing config: which provider and model serve each model alias, and how.

Loaded from YAML (``config/routing.yaml``) and validated completely before use. A config
that fails any rule is rejected as a whole, with every problem listed and located
(``aliases.fast.candidates.1.provider: ...``), so a bad edit never half-applies.

All durations are in seconds, and their names say so (``total_s``).
"""

from collections.abc import Collection, Mapping
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, Self

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    ValidationInfo,
    field_validator,
    model_validator,
)

from gateway.routing.capabilities import Capability

# Validation context key: the provider names the running gateway has adapters for.
KNOWN_PROVIDERS = "known_providers"

AliasName = Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9._-]{0,63}$")]


class _Config(BaseModel):
    """Config sections: immutable once loaded, no unknown keys, no type coercion."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)


# --- per candidate ---------------------------------------------------------------------------


class Timeouts(_Config):
    connect_s: float = Field(default=3.0, gt=0)
    ttft_s: float = Field(default=10.0, gt=0)  # streams: time to first token
    idle_s: float = Field(default=15.0, gt=0)  # streams: longest gap between chunks
    total_s: float = Field(default=30.0, gt=0)  # the whole attempt

    @model_validator(mode="after")
    def _parts_fit_in_total(self) -> Self:
        for name in ("connect_s", "ttft_s", "idle_s"):
            if getattr(self, name) > self.total_s:
                msg = f"{name} ({getattr(self, name)}) is longer than total_s ({self.total_s})"
                raise ValueError(msg)
        return self


class Candidate(_Config):
    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)
    weight: int = Field(default=1, ge=0)  # weighted strategies only; 0 = never first
    timeouts: Timeouts = Timeouts()

    @field_validator("provider")
    @classmethod
    def _provider_is_known(cls, provider: str, info: ValidationInfo) -> str:
        known: Collection[str] | None = (info.context or {}).get(KNOWN_PROVIDERS)
        if known is not None and provider not in known:
            msg = f"unknown provider {provider!r} (known: {', '.join(sorted(known))})"
            raise ValueError(msg)
        return provider


# --- per provider model (the capability registry) ---------------------------------------


class ModelSpec(_Config):
    """What one provider model can do. Every model a candidate names must have one."""

    # YAML lists names (`[streaming, tools]`); they become one Capability flag value.
    capabilities: Capability = Field(default=Capability(0), strict=False)
    context_window: int = Field(ge=1)  # tokens, input and output together

    @field_validator("capabilities", mode="before")
    @classmethod
    def _parse_names(cls, value: object) -> Capability:
        if isinstance(value, Capability):
            return value  # built in Python, not from YAML
        if isinstance(value, list) and all(isinstance(name, str) for name in value):
            return Capability.parse(value)
        msg = "must be a list of capability names, e.g. [tools, vision]"
        raise ValueError(msg)


# --- per alias -----------------------------------------------------------------------------


class Strategy(StrEnum):
    FAILOVER = "failover"  # always in listed order
    WEIGHTED_FAILOVER = "weighted_failover"  # first pick by weight, the rest as fallbacks


class AliasConfig(_Config):
    # strict=False only here: YAML gives a str, and strict mode wants a Strategy instance.
    # Non-strict still accepts only the enum's values ("failover", "weighted_failover").
    strategy: Strategy = Field(default=Strategy.FAILOVER, strict=False)
    candidates: list[Candidate] = Field(min_length=1, max_length=10)

    @model_validator(mode="after")
    def _candidates_make_sense(self) -> Self:
        pairs = [(c.provider, c.model) for c in self.candidates]
        duplicates = sorted({f"{p}/{m}" for p, m in pairs if pairs.count((p, m)) > 1})
        if duplicates:
            msg = f"duplicate candidates: {', '.join(duplicates)}"
            raise ValueError(msg)
        if self.strategy is Strategy.FAILOVER:
            weighted = [i for i, c in enumerate(self.candidates) if "weight" in c.model_fields_set]
            if weighted:
                msg = (
                    f"candidates {weighted} set a weight, which strategy 'failover' ignores; "
                    "use 'weighted_failover' or remove the weights"
                )
                raise ValueError(msg)
        elif not any(c.weight > 0 for c in self.candidates):
            msg = "weighted_failover needs at least one candidate with weight > 0"
            raise ValueError(msg)
        return self


class CacheConfig(_Config):
    enabled: bool = False
    ttl_s: int = Field(default=3600, ge=1, le=7 * 24 * 3600)


# --- global ---------------------------------------------------------------------------------


class RetryConfig(_Config):
    max_attempts: int = Field(default=3, ge=1, le=10)  # per request, across all candidates
    base_s: float = Field(default=0.2, gt=0)
    cap_s: float = Field(default=3.0, gt=0)
    # The retry budget, per provider: retries may add at most budget_ratio on top of
    # first attempts, plus budget_floor retries always allowed, over budget_window_s.
    budget_ratio: float = Field(default=0.1, ge=0, le=1)
    budget_floor: int = Field(default=10, ge=0)
    budget_window_s: float = Field(default=10.0, gt=0)

    @model_validator(mode="after")
    def _cap_at_least_base(self) -> Self:
        if self.cap_s < self.base_s:
            msg = f"cap_s ({self.cap_s}) is smaller than base_s ({self.base_s})"
            raise ValueError(msg)
        return self


class BreakerConfig(_Config):
    window: int = Field(default=20, ge=1)  # last N calls considered
    min_calls: int = Field(default=10, ge=1)
    failure_rate: float = Field(default=0.5, gt=0, le=1)  # open above this
    cooldown_s: float = Field(default=20.0, gt=0)
    half_open_probes: int = Field(default=2, ge=1)

    @model_validator(mode="after")
    def _min_calls_fit_in_window(self) -> Self:
        if self.min_calls > self.window:
            msg = f"min_calls ({self.min_calls}) is larger than window ({self.window})"
            raise ValueError(msg)
        return self


class BulkheadConfig(_Config):
    """Concurrent calls each provider may have in flight (see ``resilience/bulkhead.py``)."""

    max_concurrent: int = Field(default=64, ge=1)  # per provider, unless overridden below
    max_wait_s: float = Field(default=0.05, ge=0)  # for a free slot, before falling back
    providers: dict[str, Annotated[int, Field(ge=1)]] = Field(default_factory=dict)

    @field_validator("providers")
    @classmethod
    def _providers_are_known(
        cls, providers: dict[str, int], info: ValidationInfo
    ) -> dict[str, int]:
        known: Collection[str] | None = (info.context or {}).get(KNOWN_PROVIDERS)
        unknown = sorted(set(providers) - set(known)) if known is not None else []
        if unknown:
            msg = f"unknown providers {unknown} (known: {', '.join(sorted(known or ()))})"
            raise ValueError(msg)
        return providers


class RoutingConfig(_Config):
    version: int = Field(ge=1)  # bump on every change: logs and cache keys record it
    aliases: dict[AliasName, AliasConfig] = Field(min_length=1)
    # provider -> provider model -> what it can do
    models: dict[str, dict[str, ModelSpec]] = Field(default_factory=dict)
    cache: dict[str, CacheConfig] = Field(default_factory=dict)  # per alias; absent = off
    retry: RetryConfig = RetryConfig()
    breaker: BreakerConfig = BreakerConfig()
    bulkhead: BulkheadConfig = BulkheadConfig()

    @field_validator("models")
    @classmethod
    def _model_providers_are_known(
        cls, models: dict[str, dict[str, ModelSpec]], info: ValidationInfo
    ) -> dict[str, dict[str, ModelSpec]]:
        known: Collection[str] | None = (info.context or {}).get(KNOWN_PROVIDERS)
        unknown = sorted(set(models) - set(known)) if known is not None else []
        if unknown:
            msg = f"unknown providers {unknown} (known: {', '.join(sorted(known or ()))})"
            raise ValueError(msg)
        return models

    @model_validator(mode="after")
    def _every_candidate_has_a_spec(self) -> Self:
        missing = sorted(
            {
                f"{c.provider}/{c.model} (alias {alias!r})"
                for alias, alias_config in self.aliases.items()
                for c in alias_config.candidates
                if c.model not in self.models.get(c.provider, {})
            }
        )
        if missing:
            msg = (
                f"no capabilities declared for {', '.join(missing)}; "
                "add each under models.<provider>.<model>"
            )
            raise ValueError(msg)
        return self

    def spec(self, candidate: Candidate) -> ModelSpec:
        """The candidate's model spec. Always present: validation guarantees it."""
        return self.models[candidate.provider][candidate.model]

    @model_validator(mode="after")
    def _cache_entries_name_aliases(self) -> Self:
        unknown = sorted(set(self.cache) - set(self.aliases))
        if unknown:
            msg = f"cache settings for unknown aliases: {', '.join(unknown)}"
            raise ValueError(msg)
        return self

    def cache_for(self, alias: str) -> CacheConfig:
        return self.cache.get(alias, CacheConfig())


# --- loading -------------------------------------------------------------------------------


class RoutingConfigError(Exception):
    """The config can't be used. The message lists every problem found."""


class _StrictLoader(yaml.SafeLoader):
    """``yaml.SafeLoader`` that also rejects duplicate keys.

    Plain YAML keeps the *last* value for a repeated key, silently: a second ``fast:``
    alias pasted lower in the file would replace the first without a word.
    """


def _construct_mapping(loader: _StrictLoader, node: yaml.MappingNode) -> dict[Any, Any]:
    seen: set[Any] = set()
    for key_node, _ in node.value:
        key = loader.construct_object(key_node)
        if key in seen:
            raise yaml.constructor.ConstructorError(
                "while reading a mapping",
                node.start_mark,
                f"found duplicate key {key!r}",
                key_node.start_mark,
            )
        seen.add(key)
    return loader.construct_mapping(node)


_StrictLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_mapping)


def _describe(error: ValidationError) -> str:
    lines = []
    for problem in error.errors():
        location = ".".join(str(part) for part in problem["loc"]) or "(top level)"
        message = problem["msg"].removeprefix("Value error, ")
        lines.append(f"  {location}: {message}")
    return "\n".join(lines)


def parse_routing_config(
    data: Mapping[str, Any], *, known_providers: Collection[str] | None = None
) -> RoutingConfig:
    """Validate already-parsed config data. ``known_providers=None`` skips that check."""
    try:
        return RoutingConfig.model_validate(data, context={KNOWN_PROVIDERS: known_providers})
    except ValidationError as exc:
        count = exc.error_count()
        msg = f"invalid routing config ({count} problem{'s' if count > 1 else ''}):\n"
        raise RoutingConfigError(msg + _describe(exc)) from None


def load_routing_config(
    path: Path, *, known_providers: Collection[str] | None = None
) -> RoutingConfig:
    """Read, parse and validate the routing config at ``path``."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        msg = f"cannot read routing config {path}: {exc.strerror or exc}"
        raise RoutingConfigError(msg) from None
    try:
        # SafeLoader builds only plain data (dicts, lists, strings, numbers). yaml.load
        # with the full loader can construct arbitrary Python objects from tags like
        # !!python/object/apply: loading an untrusted file would run code.
        data = yaml.load(text, Loader=_StrictLoader)  # noqa: S506 - a SafeLoader subclass
    except yaml.YAMLError as exc:
        msg = f"routing config {path} is not valid YAML: {exc}"
        raise RoutingConfigError(msg) from None
    if not isinstance(data, dict):
        msg = f"routing config {path} must be a mapping at the top level"
        raise RoutingConfigError(msg)
    try:
        return parse_routing_config(data, known_providers=known_providers)
    except RoutingConfigError as exc:
        raise RoutingConfigError(f"{path}: {exc}") from None
