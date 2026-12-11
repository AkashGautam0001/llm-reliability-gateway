"""What a request needs from a model, and how big it is.

A model's optional features are a set of flags (``Capability``). A request *requires*
some of them, and a candidate can serve it only if it has them all; that is one bit test:
``required in available``. Its size, compared with the model's context window, is an
estimate: no tokenizer runs here (each provider counts differently, and tokenizing every
request costs time), so the estimate is deliberately optimistic, filtering out only
requests that clearly can't fit. The provider stays the authority on the rest.
"""

import math
from enum import Flag, auto
from functools import reduce
from operator import or_

from gateway.domain import ChatRequest, ImagePart, Role


class Capability(Flag):
    """Optional model features a request may depend on. Plain text chat is not one of
    them: every model can do it."""

    STREAMING = auto()
    TOOLS = auto()
    JSON_MODE = auto()  # response_format: JSON object or JSON schema
    VISION = auto()  # image inputs

    @classmethod
    def parse(cls, names: list[str]) -> "Capability":
        """``["tools", "vision"]`` -> ``Capability.TOOLS | Capability.VISION``."""
        unknown = [name for name in names if name.upper() not in cls.__members__]
        if unknown:
            known = ", ".join(sorted(name.lower() for name in cls.__members__))
            msg = f"unknown capabilities {unknown} (known: {known})"
            raise ValueError(msg)
        return reduce(or_, (cls[name.upper()] for name in names), cls(0))

    def names(self) -> list[str]:
        """The members' config names, e.g. ``["json_mode", "tools"]``."""
        return sorted(member.name.lower() for member in self if member.name)


def required_capabilities(request: ChatRequest, *, streaming: bool) -> Capability:
    """The capabilities a candidate must have to serve ``request``."""
    required = Capability(0)
    if streaming:
        required |= Capability.STREAMING
    # Tool definitions, or a conversation that already contains tool calls and results:
    # either way, the model must understand tools.
    if request.tools or any(m.tool_calls or m.role is Role.TOOL for m in request.messages):
        required |= Capability.TOOLS
    if request.response_format is not None:
        required |= Capability.JSON_MODE
    if any(isinstance(part, ImagePart) for m in request.messages for part in m.content):
        required |= Capability.VISION
    return required


# Rough conversions, chosen to *under*estimate: about 4 characters per token for English
# text (fewer for code and most other languages, so real counts are higher), and a low
# fixed cost per image (providers charge ~85 to ~1,600 tokens depending on size).
CHARS_PER_TOKEN = 4
TOKENS_PER_IMAGE = 85


def estimate_tokens(request: ChatRequest) -> int:
    """A lower-bound estimate of the context the request needs: its input plus the
    output it reserves with ``max_tokens``."""
    chars = 0
    images = 0
    for message in request.messages:
        for part in message.content:
            if isinstance(part, ImagePart):
                images += 1
            else:
                chars += len(part.text)
        chars += sum(len(call.name) + len(call.arguments) for call in message.tool_calls)
    for tool in request.tools:
        chars += len(tool.name) + len(tool.description or "") + len(str(tool.parameters or ""))
    input_tokens = math.ceil(chars / CHARS_PER_TOKEN) + images * TOKENS_PER_IMAGE
    return input_tokens + (request.max_tokens or 0)
