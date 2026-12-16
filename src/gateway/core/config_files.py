"""Reading the gateway's YAML config files (routing, pricing) safely and reporting problems.

Shared by every config loader, so they all reject the same mistakes the same way.
"""

from typing import Any

import yaml
from pydantic import ValidationError


class StrictLoader(yaml.SafeLoader):
    """``yaml.SafeLoader`` that also rejects duplicate keys.

    SafeLoader builds only plain data (dicts, lists, strings, numbers). ``yaml.load``
    with the full loader can construct arbitrary Python objects from tags like
    ``!!python/object/apply``: loading an untrusted file would run code.

    Plain YAML keeps the *last* value for a repeated key, silently: a second ``fast:``
    alias pasted lower in the file would replace the first without a word.
    """


def _construct_mapping(loader: StrictLoader, node: yaml.MappingNode) -> dict[Any, Any]:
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


StrictLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_mapping)


def describe_errors(error: ValidationError) -> str:
    """Every problem, one per line, located by its path in the file (``a.b.0.c: ...``)."""
    lines = []
    for problem in error.errors():
        location = ".".join(str(part) for part in problem["loc"]) or "(top level)"
        message = problem["msg"].removeprefix("Value error, ")
        lines.append(f"  {location}: {message}")
    return "\n".join(lines)
