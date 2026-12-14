"""API key primitives: generate, parse, hash and verify. No I/O, no HTTP.

A key looks like ``gw_prod_3f9a1c0b7d2e_<43 random characters>``:

- ``gw``: says what the string is, so secret scanners (and people) recognise a leaked one.
- ``prod``: the gateway environment the key was issued for. A dev key is useless in prod.
- ``3f9a1c0b7d2e``: the prefix, public and unique. It finds the key's row in one indexed
  lookup, and is safe to show in logs and dashboards.
- the secret: 32 bytes from ``secrets`` (the OS's CSPRNG), base64url-encoded.

Only ``HMAC-SHA256(pepper, whole key)`` is stored. Why HMAC with a server-side pepper,
not a plain hash and not bcrypt:

- A plain SHA-256 of a 256-bit random secret can't be brute-forced either, but with
  HMAC a stolen database alone is not enough: the pepper lives in the environment.
- bcrypt/argon2 are slow on purpose, to protect low-entropy passwords. Our secrets
  are full-entropy, so the slowness would buy nothing and cost every request.

Hashing the whole key, not just the secret, binds the env and prefix to the hash: a
valid secret moved under another prefix or environment doesn't verify.
"""

import hashlib
import hmac
import re
import secrets
from dataclasses import dataclass, field
from typing import Final, get_args

from pydantic import SecretStr

from gateway.settings import Environment

SCHEME: Final = "gw"
PREFIX_BYTES: Final = 6  # 12 hex characters: 48 bits, so prefix collisions are negligible
SECRET_BYTES: Final = 32  # 256 bits of entropy
_SECRET_CHARS: Final = 43  # base64url of 32 bytes, without padding

_ENVIRONMENTS: Final = get_args(Environment)
_KEY_PATTERN: Final = re.compile(
    rf"{SCHEME}_(?P<env>{'|'.join(_ENVIRONMENTS)})"
    rf"_(?P<prefix>[0-9a-f]{{{PREFIX_BYTES * 2}}})"
    rf"_(?P<secret>[A-Za-z0-9_-]{{{_SECRET_CHARS}}})"
)
# Parsing rejects anything longer before running the regex at all.
MAX_KEY_LENGTH: Final = (
    len(SCHEME) + 1 + max(map(len, _ENVIRONMENTS)) + 1 + PREFIX_BYTES * 2 + 1 + _SECRET_CHARS
)


class MalformedApiKeyError(ValueError):
    """The string is not an API key of ours. Never carries the string itself."""


@dataclass(frozen=True, slots=True)
class ApiKeyParts:
    """A key in its parts. ``repr`` and ``str`` never show the secret."""

    env: Environment
    prefix: str
    secret: str = field(repr=False)

    def plaintext(self) -> str:
        """The full key, to show the user once. Deliberately not ``__str__``: printing
        or logging a key by accident must not reveal it."""
        return f"{SCHEME}_{self.env}_{self.prefix}_{self.secret}"

    def __str__(self) -> str:
        return f"{SCHEME}_{self.env}_{self.prefix}_***"


def generate_api_key(env: Environment) -> ApiKeyParts:
    """A new random key for ``env``. ``secrets``, never ``random``: ``random`` is
    predictable from its earlier outputs."""
    return ApiKeyParts(
        env=env,
        prefix=secrets.token_hex(PREFIX_BYTES),
        secret=secrets.token_urlsafe(SECRET_BYTES),
    )


def parse_api_key(raw: str) -> ApiKeyParts:
    """Split a presented key into its parts, or raise ``MalformedApiKeyError``.

    A cheap, local check: a malformed key is refused before any database lookup.
    """
    if len(raw) > MAX_KEY_LENGTH:
        raise MalformedApiKeyError("API key is too long")
    match = _KEY_PATTERN.fullmatch(raw)
    if match is None:
        raise MalformedApiKeyError("API key is malformed")
    env: Environment = match["env"]  # type: ignore[assignment]  # the regex allows only these
    return ApiKeyParts(env=env, prefix=match["prefix"], secret=match["secret"])


def hash_api_key(key: ApiKeyParts, pepper: SecretStr) -> bytes:
    """HMAC-SHA256 of the whole key: the 32 bytes stored in ``api_keys.key_hash``."""
    return hmac.digest(pepper.get_secret_value().encode(), key.plaintext().encode(), hashlib.sha256)


def verify_api_key(key: ApiKeyParts, stored_hash: bytes, pepper: SecretStr) -> bool:
    """Whether ``key`` is the one ``stored_hash`` was made from.

    ``hmac.compare_digest`` takes the same time wherever the bytes first differ. A plain
    ``==`` returns at the first mismatch, so its timing tells an attacker how many
    leading bytes they already have right.
    """
    return hmac.compare_digest(hash_api_key(key, pepper), stored_hash)
