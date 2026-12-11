"""Token counts: estimated from text when no provider has counted them, and the meter
that settles a stream's usage.

The provider's own count is always preferred: it is what we are billed for. Estimates
are a fallback (a stream that failed or was abandoned before its usage arrived) and for
decisions made before the call (does the request fit the context window?). No tokenizer
runs here: each provider counts differently, and tokenizing every request costs time.
"""

import math
from dataclasses import dataclass

from gateway.domain.chat import ChatChunk, ChatRequest, ImagePart, Usage

# Rough conversions, chosen to *under*estimate: about 4 characters per token for English
# text (fewer for code and most other languages, so real counts are higher), and a low
# fixed cost per image (providers charge ~85 to ~1,600 tokens depending on size).
CHARS_PER_TOKEN = 4
TOKENS_PER_IMAGE = 85


def estimate_text_tokens(chars: int) -> int:
    return math.ceil(chars / CHARS_PER_TOKEN)


def estimate_input_tokens(request: ChatRequest) -> int:
    """The prompt's size: messages, tool calls in the history, and tool definitions."""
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
    return estimate_text_tokens(chars) + images * TOKENS_PER_IMAGE


@dataclass(slots=True)
class UsageMeter:
    """Watches a stream's chunks go by and, at the end, says what it cost.

    If the provider reported usage (the last chunk of a complete stream), that is the
    answer. Otherwise (an error mid-stream, a client that left, a provider that doesn't
    report it) the usage is estimated from the prompt and the output relayed so far, and
    flagged as an estimate. The provider may have generated more than we relayed, so an
    estimate after a failure is a lower bound.
    """

    input_estimate: int
    output_chars: int = 0
    reported: Usage | None = None

    @classmethod
    def for_request(cls, request: ChatRequest) -> "UsageMeter":
        return cls(input_estimate=estimate_input_tokens(request))

    def observe(self, chunk: ChatChunk) -> None:
        if chunk.usage is not None:
            self.reported = chunk.usage
        self.output_chars += len(chunk.content or "") + len(chunk.refusal or "")
        for call in chunk.tool_calls:
            self.output_chars += len(call.name or "") + len(call.arguments or "")

    def settle(self) -> tuple[Usage, bool]:
        """The usage, and whether it is an estimate."""
        if self.reported is not None:
            return self.reported, False
        return Usage(self.input_estimate, estimate_text_tokens(self.output_chars)), True
