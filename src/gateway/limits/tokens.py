"""Counting a prompt's tokens before the call, to reserve tokens-per-minute capacity.

The count only has to be close: the reservation is settled to the provider's own count
once the call is over (see ``TokenReservation``). So one tokenizer, OpenAI's
``o200k_base``, stands in for every provider. Anthropic and others count a little
differently, and the settlement corrects that.

Loading an encoding is slow (it parses a ~4 MB BPE file, downloaded on first use and
cached under ``TIKTOKEN_CACHE_DIR``), so it happens once, at startup, in a thread, and
``functools.cache`` keeps the result. If it can't be loaded (no network and no cached
file), the character heuristic from ``gateway.domain`` takes over: a worse estimate,
but still an estimate, and the settlement still corrects it.
"""

import asyncio
import functools
from typing import Final

import tiktoken

from gateway.core.logging import get_logger
from gateway.domain import ChatRequest, ImagePart, estimate_input_tokens
from gateway.domain.tokens import TOKENS_PER_IMAGE

ENCODING_NAME: Final = "o200k_base"
# Each message costs a few tokens of framing (role, separators) on top of its text, and
# the reply is primed with a few more. OpenAI's published figures for its chat models.
TOKENS_PER_MESSAGE: Final = 3
REPLY_PRIMING_TOKENS: Final = 3

log = get_logger("gateway.limits")


@functools.cache
def load_encoding() -> tiktoken.Encoding | None:
    """The tokenizer, or None if it can't be loaded. Loaded at most once per process.

    A failure is cached too: a gateway that can't download the file now won't try again
    on every request.
    """
    try:
        return tiktoken.get_encoding(ENCODING_NAME)
    # Anything: a network error, a corrupt cached file, a missing plugin. Whatever it
    # is, the heuristic is a safe answer, and the gateway must not fail to start over it.
    except Exception as exc:
        log.warning("tokenizer_unavailable", encoding=ENCODING_NAME, error_type=type(exc).__name__)
        return None


async def warm_up(timeout_s: float = 10.0) -> tiktoken.Encoding | None:
    """Load the tokenizer off the event loop, for at most ``timeout_s``; None if it can't
    be had by then (a download that hangs must not hold startup up)."""
    try:
        return await asyncio.wait_for(asyncio.to_thread(load_encoding), timeout_s)
    except TimeoutError:
        log.warning("tokenizer_unavailable", encoding=ENCODING_NAME, error_type="TimeoutError")
        return None


def count_prompt_tokens(request: ChatRequest, encoding: tiktoken.Encoding | None) -> int:
    """The prompt's tokens: messages, tool calls in the history and tool definitions.

    With no ``encoding``, the character heuristic's estimate instead.
    """
    if encoding is None:
        return estimate_input_tokens(request)

    def count(text: str) -> int:
        # encode_ordinary: text such as "<|endoftext|>" in a prompt is just text, not a
        # special token (plain encode() would raise on it).
        return len(encoding.encode_ordinary(text)) if text else 0

    tokens = REPLY_PRIMING_TOKENS
    for message in request.messages:
        tokens += TOKENS_PER_MESSAGE + count(message.name or "")
        for part in message.content:
            tokens += TOKENS_PER_IMAGE if isinstance(part, ImagePart) else count(part.text)
        for call in message.tool_calls:
            tokens += count(call.name) + count(call.arguments)
    for tool in request.tools:
        tokens += count(tool.name) + count(tool.description or "")
        tokens += count(str(tool.parameters or ""))
    return tokens
