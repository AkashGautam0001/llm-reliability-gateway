"""Response-cache keys: what makes two requests "the same request".

A cache is only as correct as its key. Two requests that could get different answers
must never share a key (or one caller gets the other's answer), and two that can't should
share one (or the cache never hits). So the key is a hash of a *canonical* form of
everything that can change the answer, and nothing else:

* the tenant: answers never cross tenants, however identical the prompts;
* the resolved model: the alias, the routing config version, and the provider models
  behind the alias, so a routing change never serves answers from the old models;
* the messages, the sampling parameters, the response format and the tools.

``user`` and ``metadata`` are left out: they label a request for the caller's records and
don't change what the model says. Neither is ``stream``: a streamed and a plain request get
the same answer, only delivered differently.

The canonical form is JSON with sorted keys and no insignificant whitespace, so field
order and formatting can't split one request into two keys. Numbers are compared as JSON
numbers: ``0``, ``0.0`` and ``-0.0`` are the same value. The *text* of the messages is
kept exactly, whitespace and Unicode form included: the model sees those characters, and
``"a  b"`` can be tokenised, and answered, differently from ``"a b"``.

The tenant is in the key twice: hashed with the rest, and in clear as the key's prefix
(``cache:{tenant}:{hash}``). The prefix keeps each tenant's entries in their own
namespace, so they can be found, counted or flushed per tenant with a ``SCAN`` on the
prefix, and isolation doesn't rest on the hash alone.
"""

import hashlib
import json
import uuid
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from typing import Any, Final

from gateway.domain import ChatRequest
from gateway.routing.config import RoutingConfig

# Bump when the key's derivation changes, so entries made the old way are never read.
KEY_SCHEME: Final = 1
KEY_PREFIX: Final = "cache"


def resolved_model(config: RoutingConfig, alias: str) -> str:
    """The alias as it resolves under ``config``: its name, the config version, and the
    provider models that may answer, e.g. ``fast@3:mock/mock-small``.

    The version alone would do if every edit bumped it; the models are listed too, so a
    forgotten bump can't serve one model's cached answers as another's.
    """
    models = sorted({f"{c.provider}/{c.model}" for c in config.aliases[alias].candidates})
    return f"{alias}@{config.version}:{','.join(models)}"


def canonical_json(value: Any) -> bytes:
    """``value`` as canonical JSON: sorted keys, no whitespace between tokens, UTF-8.

    Equal values give equal bytes. Dataclasses (the domain types) become objects tagged
    with their type, so a text part and an image part can never encode alike.
    """
    return json.dumps(
        _plain(value), sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode()


def cache_key(tenant_id: uuid.UUID, model: str, request: ChatRequest) -> str:
    """The cache key for ``request`` from ``tenant_id``, with ``model`` from
    ``resolved_model``: ``cache:{tenant}:{sha256 hex}``."""
    payload = {
        "scheme": KEY_SCHEME,
        "tenant": str(tenant_id),
        "model": model,
        "messages": request.messages,
        "params": {
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
            "top_p": request.top_p,
            "presence_penalty": request.presence_penalty,
            "frequency_penalty": request.frequency_penalty,
            "stop": request.stop,
            "seed": request.seed,
        },
        "format": request.response_format,
        "tools": {
            "tools": request.tools,
            "choice": request.tool_choice,
            "parallel": request.parallel_tool_calls,
        },
    }
    digest = hashlib.sha256(canonical_json(payload)).hexdigest()
    return f"{KEY_PREFIX}:{tenant_id}:{digest}"


def _plain(value: Any) -> Any:
    """``value`` as plain JSON data, with numbers normalised."""
    if is_dataclass(value) and not isinstance(value, type):
        plain = {f.name: _plain(getattr(value, f.name)) for f in fields(value)}
        return {"type": type(value).__name__, **plain}
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(v) for v in value]
    # bool is an int subclass, but True must stay true, not become 1.
    if isinstance(value, float) and value.is_integer():
        return int(value)  # 0.0, -0.0 and 0 are one JSON number; 1e300 stays exact too
    return value
