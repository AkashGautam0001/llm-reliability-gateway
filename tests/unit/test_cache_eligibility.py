"""Which requests may use the response cache, and the headers that steer it."""

import pytest
from starlette.datastructures import Headers

from gateway.cache import BypassReason, CacheDirectives, bypass_reason
from gateway.domain import ChatRequest, Message, Role, TextPart, ToolSpec
from gateway.routing import CacheConfig

ON = CacheConfig(enabled=True)
NONE = CacheDirectives()


def request(*, temperature: float | None = 0.0, tools: bool = False) -> ChatRequest:
    return ChatRequest(
        model="fast",
        messages=(Message(role=Role.USER, content=(TextPart("hi"),)),),
        temperature=temperature,
        tools=(ToolSpec(name="f"),) if tools else (),
    )


def directives(**headers: str) -> CacheDirectives:
    return CacheDirectives.from_headers(Headers(headers))


# --- headers ----------------------------------------------------------------------------------


def test_no_headers_mean_no_directives() -> None:
    assert directives() == CacheDirectives(no_cache=False, opt_in=False)


@pytest.mark.parametrize(
    "value",
    [
        "no-cache",
        "no-store",
        "NO-CACHE",
        "max-age=0, no-cache",
        ' no-cache="x-y" ',
        "private,no-store",
    ],
)
def test_cache_control_no_cache(value: str) -> None:
    assert directives(**{"Cache-Control": value}).no_cache is True


@pytest.mark.parametrize("value", ["", "max-age=60", "no-transform", "nocache", "public"])
def test_other_cache_control_directives_are_ignored(value: str) -> None:
    assert directives(**{"Cache-Control": value}).no_cache is False


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("true", True),
        ("TRUE", True),
        ("1", True),
        (" true ", True),
        ("false", False),
        ("0", False),
        ("yes", False),
        ("", False),
    ],
)
def test_opt_in_header(value: str, expected: bool) -> None:
    assert directives(**{"X-Cache-Opt-In": value}).opt_in is expected


# --- eligibility ----------------------------------------------------------------------------


def test_deterministic_request_is_eligible() -> None:
    assert bypass_reason(request(), ON, NONE) is None
    assert bypass_reason(request(temperature=0), ON, NONE) is None


def test_disabled_alias_bypasses_whatever_the_request() -> None:
    assert bypass_reason(request(), CacheConfig(), NONE) is BypassReason.DISABLED


def test_no_cache_header_bypasses() -> None:
    assert bypass_reason(request(), ON, CacheDirectives(no_cache=True)) is BypassReason.NO_CACHE


@pytest.mark.parametrize("temperature", [None, 0.7, 2.0])
def test_sampled_requests_need_the_opt_in(temperature: float | None) -> None:
    req = request(temperature=temperature)

    assert bypass_reason(req, ON, NONE) is BypassReason.NONDETERMINISTIC
    assert bypass_reason(req, ON, CacheDirectives(opt_in=True)) is None


def test_tools_need_the_alias_to_allow_them() -> None:
    req = request(tools=True)

    assert bypass_reason(req, ON, NONE) is BypassReason.TOOLS
    assert bypass_reason(req, ON, CacheDirectives(opt_in=True)) is BypassReason.TOOLS
    assert bypass_reason(req, CacheConfig(enabled=True, allow_tools=True), NONE) is None


def test_reasons_are_checked_in_a_fixed_order() -> None:
    worst = request(temperature=1.0, tools=True)
    no_cache = CacheDirectives(no_cache=True)

    assert bypass_reason(worst, CacheConfig(), no_cache) is BypassReason.DISABLED
    assert bypass_reason(worst, ON, no_cache) is BypassReason.NO_CACHE
    assert bypass_reason(worst, ON, NONE) is BypassReason.NONDETERMINISTIC
