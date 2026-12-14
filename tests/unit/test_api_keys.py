"""API key primitives: format, round-trip, hashing, and that any tampering fails."""

import string
from dataclasses import replace

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import SecretStr

from gateway.auth.keys import (
    MAX_KEY_LENGTH,
    ApiKeyParts,
    MalformedApiKeyError,
    generate_api_key,
    hash_api_key,
    parse_api_key,
    verify_api_key,
)

PEPPER = SecretStr("test-pepper-" + "x" * 32)
URLSAFE = set(string.ascii_letters + string.digits + "-_")

environments = st.sampled_from(["dev", "test", "prod"])


# --- format -----------------------------------------------------------------------------------


@pytest.mark.parametrize("env", ["dev", "test", "prod"])
def test_generated_key_has_the_documented_format(env: str) -> None:
    key = generate_api_key(env)  # type: ignore[arg-type]
    plain = key.plaintext()

    scheme, key_env, prefix, secret = plain.split("_", 3)
    assert (scheme, key_env) == ("gw", env)
    assert len(prefix) == 12
    assert set(prefix) <= set("0123456789abcdef")
    assert len(secret) == 43
    assert set(secret) <= URLSAFE
    assert len(plain) <= MAX_KEY_LENGTH


def test_keys_are_unique() -> None:
    keys = [generate_api_key("test") for _ in range(1000)]

    assert len({k.prefix for k in keys}) == 1000
    assert len({k.secret for k in keys}) == 1000


def test_str_and_repr_never_show_the_secret() -> None:
    key = generate_api_key("prod")

    assert key.secret not in str(key)
    assert key.secret not in repr(key)
    assert key.secret not in f"{key}"
    assert str(key) == f"gw_prod_{key.prefix}_***"
    assert key.prefix in repr(key)


# --- parsing ----------------------------------------------------------------------------------


@given(env=environments)
def test_parse_round_trips_every_generated_key(env: str) -> None:
    key = generate_api_key(env)  # type: ignore[arg-type]

    assert parse_api_key(key.plaintext()) == key


def test_parse_keeps_underscores_inside_the_secret() -> None:
    """base64url secrets may contain `_`, the separator: only the first three split."""
    secret = "_" * 43

    key = parse_api_key(f"gw_dev_0123456789ab_{secret}")

    assert key == ApiKeyParts(env="dev", prefix="0123456789ab", secret=secret)


VALID = "gw_dev_0123456789ab_" + "A" * 43


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "gw",
        "sk-" + "A" * 48,  # another vendor's key
        VALID.replace("gw_", "xx_"),  # wrong scheme
        VALID.replace("_dev_", "_staging_"),  # unknown environment
        VALID.replace("_dev_", "_DEV_"),
        VALID.replace("0123456789ab", "0123456789AB"),  # prefix must be lowercase hex
        VALID.replace("0123456789ab", "0123456789a"),  # prefix too short
        VALID.replace("0123456789ab", "0123456789zz"),
        VALID[:-1],  # secret too short
        VALID + "A",  # secret too long
        VALID[:-1] + "=",  # not base64url
        VALID[:-1] + "+",
        " " + VALID,  # no trimming: the Bearer parser does that
        VALID + "\n",
        "gw_dev_0123456789ab" + "A" * 44,  # missing separator
    ],
)
def test_parse_rejects_malformed_keys(raw: str) -> None:
    with pytest.raises(MalformedApiKeyError) as exc_info:
        parse_api_key(raw)

    if raw:
        assert raw not in str(exc_info.value)


def test_parse_rejects_huge_input_before_matching() -> None:
    with pytest.raises(MalformedApiKeyError, match="too long"):
        parse_api_key(VALID + "A" * 10_000)


def test_the_longest_valid_key_is_accepted() -> None:
    longest = "gw_prod_0123456789ab_" + "A" * 43

    assert len(longest) == MAX_KEY_LENGTH
    assert parse_api_key(longest).env == "prod"


# --- hashing and verification -----------------------------------------------------------------


def test_hash_is_32_bytes_and_deterministic() -> None:
    key = generate_api_key("test")

    digest = hash_api_key(key, PEPPER)

    assert len(digest) == 32  # fits api_keys.key_hash, LargeBinary(32)
    assert hash_api_key(key, PEPPER) == digest


def test_verify_accepts_the_key_the_hash_was_made_from() -> None:
    key = generate_api_key("test")
    stored = hash_api_key(key, PEPPER)

    presented = parse_api_key(key.plaintext())

    assert verify_api_key(presented, stored, PEPPER)


def test_a_different_pepper_fails() -> None:
    """A stolen hash is useless without the server's pepper."""
    key = generate_api_key("test")
    stored = hash_api_key(key, PEPPER)

    assert not verify_api_key(key, stored, SecretStr("another-pepper-" + "y" * 32))


def flip(text: str) -> str:
    """``text`` with its last character changed, still in the same alphabet."""
    return text[:-1] + ("a" if text[-1] != "a" else "b")


@pytest.mark.parametrize("part", ["secret", "prefix", "env"])
def test_tampering_with_any_part_fails(part: str) -> None:
    """The whole key is hashed, so even a correct secret under another prefix or
    environment doesn't verify."""
    key = generate_api_key("test")
    stored = hash_api_key(key, PEPPER)
    if part == "env":
        tampered = replace(key, env="prod")
    else:
        tampered = replace(key, **{part: flip(getattr(key, part))})  # type: ignore[arg-type]

    assert tampered != key
    assert not verify_api_key(tampered, stored, PEPPER)


@given(env=environments, position=st.integers(min_value=0), char=st.sampled_from(sorted(URLSAFE)))
def test_any_single_character_change_fails(env: str, position: int, char: str) -> None:
    key = generate_api_key(env)  # type: ignore[arg-type]
    stored = hash_api_key(key, PEPPER)
    plain = key.plaintext()
    i = position % len(plain)
    tampered = plain[:i] + char + plain[i + 1 :]

    try:
        presented = parse_api_key(tampered)
    except MalformedApiKeyError:
        return  # refused before hashing: just as good
    assert verify_api_key(presented, stored, PEPPER) is (tampered == plain)


def test_verify_rejects_a_stored_hash_of_the_wrong_length() -> None:
    key = generate_api_key("test")

    assert not verify_api_key(key, b"", PEPPER)
    assert not verify_api_key(key, hash_api_key(key, PEPPER)[:16], PEPPER)
