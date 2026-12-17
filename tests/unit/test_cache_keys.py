"""Cache keys: canonical forms collapse equivalent requests, everything else separates them,
and no two tenants ever share a key."""

import dataclasses
import json
import re
import uuid
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from gateway.cache import cache_key, canonical_json, resolved_model
from gateway.cache.keys import KEY_PREFIX
from gateway.domain import (
    ChatRequest,
    ForcedTool,
    ImagePart,
    JsonObjectFormat,
    JsonSchemaFormat,
    Message,
    Role,
    TextPart,
    ToolCall,
    ToolSpec,
)
from gateway.routing import RoutingConfig, parse_routing_config

TENANT = uuid.UUID("00000000-0000-0000-0000-00000000000a")
OTHER_TENANT = uuid.UUID("00000000-0000-0000-0000-00000000000b")
MODEL = "fast@1:mock/mock-small"


def user(text: str) -> Message:
    return Message(role=Role.USER, content=(TextPart(text),))


def request(**changes: Any) -> ChatRequest:
    base = ChatRequest(model="fast", messages=(user("What is 2+2?"),), temperature=0.0)
    return dataclasses.replace(base, **changes)


def key(req: ChatRequest, *, tenant: uuid.UUID = TENANT, model: str = MODEL) -> str:
    return cache_key(tenant, model, req)


# --- canonical JSON --------------------------------------------------------------------------


def test_canonical_json_ignores_key_order_and_whitespace() -> None:
    a = canonical_json({"b": 1, "a": {"y": [1, 2], "x": "s"}})
    b = canonical_json(json.loads('{ "a" : { "x" : "s",\n "y" : [ 1 , 2 ] } , "b" : 1 }'))

    assert a == b == b'{"a":{"x":"s","y":[1,2]},"b":1}'


@pytest.mark.parametrize("number", [0, 0.0, -0.0])
def test_numbers_compare_as_json_numbers(number: float) -> None:
    assert canonical_json({"t": number}) == b'{"t":0}'
    assert canonical_json({"t": 1.5}) == b'{"t":1.5}'


def test_booleans_stay_booleans() -> None:
    assert canonical_json([True, 1, False, 0]) == b"[true,1,false,0]"


def test_text_is_kept_exactly() -> None:
    assert canonical_json("a  b\r\né") == '"a  b\\r\\né"'.encode()


def test_dataclasses_are_tagged_with_their_type() -> None:
    assert canonical_json(TextPart("x")) == b'{"text":"x","type":"TextPart"}'
    assert canonical_json(JsonObjectFormat()) != canonical_json(None)


# --- keys: shape and stability ----------------------------------------------------------------


def test_key_is_prefixed_by_tenant() -> None:
    assert re.fullmatch(rf"{KEY_PREFIX}:{TENANT}:[0-9a-f]{{64}}", key(request()))


def test_key_is_stable() -> None:
    assert key(request()) == key(request())
    # Pinned: a change here invalidates every cached entry, so it must be deliberate
    # (and come with a bump of KEY_SCHEME).
    assert key(request()).endswith(
        "963ce3bbf1f87bef2838f03ec839e72f416f9f4df4e0fb3f38fd20680390d86e"
    )


@pytest.mark.parametrize(
    ("a", "b"),
    [
        (request(temperature=0), request(temperature=0.0)),
        (request(temperature=-0.0), request(temperature=0.0)),
        (request(top_p=1), request(top_p=1.0)),
        (request(user="alice"), request(user="bob")),
        (request(metadata={"trace": "1"}), request()),
        (request(model="other-alias"), request()),  # the resolved model is what counts
        (
            request(response_format=JsonSchemaFormat(name="s", schema={"b": 1, "a": 2})),
            request(response_format=JsonSchemaFormat(name="s", schema={"a": 2, "b": 1})),
        ),
        (
            request(tools=(ToolSpec(name="f", parameters={"type": "object", "required": []}),)),
            request(tools=(ToolSpec(name="f", parameters={"required": [], "type": "object"}),)),
        ),
    ],
    ids=[
        "int-vs-float",
        "negative-zero",
        "top-p-int",
        "user",
        "metadata",
        "alias-name",
        "schema-key-order",
        "tool-schema-key-order",
    ],
)
def test_equivalent_requests_share_a_key(a: ChatRequest, b: ChatRequest) -> None:
    assert key(a) == key(b)


@pytest.mark.parametrize(
    "changed",
    [
        request(messages=(user("What is 2+3?"),)),
        request(messages=(user("What is 2+2? "),)),  # whitespace in text is significant
        request(messages=(user("What is"), user(" 2+2?"))),
        request(
            messages=(Message(role=Role.USER, content=(TextPart("What is"), TextPart(" 2+2?"))),)
        ),
        request(messages=(Message(role=Role.SYSTEM, content=(TextPart("What is 2+2?"),)),)),
        request(messages=(Message(role=Role.USER, content=(TextPart("What is 2+2?"),), name="n"),)),
        request(
            messages=(Message(role=Role.USER, content=(ImagePart("https://x/y.png"),)),),
        ),
        request(
            messages=(
                user("What is 2+2?"),
                Message(role=Role.ASSISTANT, tool_calls=(ToolCall("c1", "f", "{}"),)),
            ),
        ),
        request(max_tokens=10),
        request(temperature=0.5),
        request(temperature=None),
        request(top_p=0.9),
        request(presence_penalty=0.1),
        request(frequency_penalty=0.1),
        request(stop=("\n",)),
        request(seed=7),
        request(response_format=JsonObjectFormat()),
        request(response_format=JsonSchemaFormat(name="s")),
        request(tools=(ToolSpec(name="f"),)),
        request(tool_choice="none"),
        request(tool_choice=ForcedTool("f")),
        request(parallel_tool_calls=False),
    ],
    ids=[
        "text",
        "trailing-space",
        "split-messages",
        "split-parts",
        "role",
        "name",
        "image",
        "tool-call-history",
        "max-tokens",
        "temperature",
        "default-temperature",
        "top-p",
        "presence",
        "frequency",
        "stop",
        "seed",
        "json-object",
        "json-schema",
        "tools",
        "tool-choice",
        "forced-tool",
        "parallel-tools",
    ],
)
def test_anything_that_changes_the_answer_changes_the_key(changed: ChatRequest) -> None:
    assert key(changed) != key(request())


def test_model_changes_the_key() -> None:
    assert key(request(), model="fast@2:mock/mock-small") != key(request())
    assert key(request(), model="fast@1:mock/mock-large") != key(request())


def test_tenants_never_share_a_key() -> None:
    a, b = key(request(), tenant=TENANT), key(request(), tenant=OTHER_TENANT)

    assert a != b
    assert a.split(":")[2] != b.split(":")[2]  # the hash differs too, not just the prefix


texts = st.text(max_size=40)


@given(st.uuids(), st.uuids(), texts, texts)
def test_different_tenants_always_get_different_keys(
    tenant_a: uuid.UUID, tenant_b: uuid.UUID, text_a: str, text_b: str
) -> None:
    a = key(request(messages=(user(text_a),)), tenant=tenant_a)
    b = key(request(messages=(user(text_b),)), tenant=tenant_b)

    assert (a == b) == (tenant_a == tenant_b and text_a == text_b)


@given(st.lists(texts, min_size=1, max_size=4), st.lists(texts, min_size=1, max_size=4))
def test_no_collisions_from_message_boundaries(parts_a: list[str], parts_b: list[str]) -> None:
    """Encoding is unambiguous: different message lists never meet at the same key, even
    when their texts join to the same string."""
    a = request(messages=tuple(user(t) for t in parts_a))
    b = request(messages=tuple(user(t) for t in parts_b))

    assert (key(a) == key(b)) == (parts_a == parts_b)


# --- the resolved model ------------------------------------------------------------------------


def routing(version: int, *candidates: dict[str, Any]) -> RoutingConfig:
    return parse_routing_config(
        {
            "version": version,
            "aliases": {"fast": {"candidates": list(candidates)}},
            "models": {
                "mock": {
                    "small": {"context_window": 8000},
                    "large": {"context_window": 8000},
                }
            },
        }
    )


SMALL = {"provider": "mock", "model": "small"}
LARGE = {"provider": "mock", "model": "large"}


def test_resolved_model_names_alias_version_and_models() -> None:
    assert resolved_model(routing(3, SMALL, LARGE), "fast") == "fast@3:mock/large,mock/small"


def test_resolved_model_ignores_candidate_order() -> None:
    assert resolved_model(routing(1, SMALL, LARGE), "fast") == resolved_model(
        routing(1, LARGE, SMALL), "fast"
    )


def test_resolved_model_changes_with_version_or_models() -> None:
    base = resolved_model(routing(1, SMALL), "fast")

    assert resolved_model(routing(2, SMALL), "fast") != base
    assert resolved_model(routing(1, LARGE), "fast") != base  # even without a version bump
