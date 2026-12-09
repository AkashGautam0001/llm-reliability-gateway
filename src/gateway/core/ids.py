"""Identifier generation."""

import re
import uuid

# Letters, digits and a few separators, at most 128 characters. Anything else from a
# client (newlines, quotes, huge values) could forge log lines or bloat every log entry.
_SAFE_REQUEST_ID = re.compile(r"[A-Za-z0-9._:-]{1,128}")


def new_request_id() -> str:
    return uuid.uuid4().hex


def new_completion_id() -> str:
    """The gateway's id for a completion, in OpenAI's ``chatcmpl-`` format."""
    return f"chatcmpl-{uuid.uuid4().hex}"


def is_valid_request_id(value: str) -> bool:
    return _SAFE_REQUEST_ID.fullmatch(value) is not None
