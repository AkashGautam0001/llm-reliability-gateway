"""Tokens per minute without Redis: prompt counting, reservation sizing and settlement."""

import asyncio
import logging
import time
import uuid

import pytest
import tiktoken
from redis.exceptions import ConnectionError as RedisConnectionError

from gateway.domain import (
    ChatRequest,
    ImagePart,
    Message,
    Role,
    TextPart,
    ToolCall,
    ToolSpec,
    estimate_input_tokens,
)
from gateway.domain.tokens import TOKENS_PER_IMAGE
from gateway.limits import Bucket, Decision, RateLimiter, TokenReservation, count_prompt_tokens
from gateway.limits import tokens as tokens_module
from gateway.limits.rate_limiter import TOKEN_ADJUST
from gateway.limits.tokens import REPLY_PRIMING_TOKENS, TOKENS_PER_MESSAGE, load_encoding


def chat(*messages: Message, tools: tuple[ToolSpec, ...] = ()) -> ChatRequest:
    return ChatRequest(model="fast", messages=messages, tools=tools)


def user(*parts: TextPart | ImagePart) -> Message:
    return Message(role=Role.USER, content=parts)


@pytest.fixture(scope="module")
def encoding() -> tiktoken.Encoding:
    loaded = load_encoding()
    if loaded is None:
        pytest.skip("the tokenizer could not be loaded (offline, nothing cached)")
    return loaded


# --- counting the prompt ----------------------------------------------------------------------


def test_a_prompt_is_its_text_tokens_plus_the_framing(encoding: tiktoken.Encoding) -> None:
    text = "The quick brown fox jumps over the lazy dog."

    count = count_prompt_tokens(chat(user(TextPart(text))), encoding)

    expected = len(encoding.encode(text)) + TOKENS_PER_MESSAGE + REPLY_PRIMING_TOKENS
    assert count == expected


def test_images_tool_calls_and_tool_definitions_count(encoding: tiktoken.Encoding) -> None:
    plain = chat(user(TextPart("hi")))
    rich = chat(
        user(TextPart("hi"), ImagePart(url="https://example.com/cat.png")),
        Message(
            role=Role.ASSISTANT,
            tool_calls=(ToolCall(id="c1", name="lookup", arguments='{"q": "cats"}'),),
        ),
        tools=(ToolSpec(name="lookup", description="Search the catalogue."),),
    )

    extra = count_prompt_tokens(rich, encoding) - count_prompt_tokens(plain, encoding)

    # The image at its fixed price, one more message's framing, and every name and text.
    named = sum(
        len(encoding.encode(text))
        for text in ("lookup", '{"q": "cats"}', "lookup", "Search the catalogue.")
    )
    assert extra == TOKENS_PER_IMAGE + TOKENS_PER_MESSAGE + named


def test_special_token_text_in_a_prompt_is_just_text(encoding: tiktoken.Encoding) -> None:
    # tiktoken's encode() raises on this by default; a client must not be able to make
    # the gateway fail by typing it.
    count = count_prompt_tokens(chat(user(TextPart("<|endoftext|>"))), encoding)

    assert count > TOKENS_PER_MESSAGE + REPLY_PRIMING_TOKENS


def test_without_a_tokenizer_the_heuristic_estimates() -> None:
    request = chat(user(TextPart("x" * 400)))

    assert count_prompt_tokens(request, None) == estimate_input_tokens(request) == 100


def test_a_tokenizer_that_cannot_load_is_logged_and_skipped(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def offline(name: str) -> tiktoken.Encoding:
        raise OSError("no network")

    monkeypatch.setattr(tiktoken, "get_encoding", offline)

    with caplog.at_level(logging.WARNING, logger="gateway.limits"):
        # __wrapped__: past the cache, which may already hold the real encoding.
        assert load_encoding.__wrapped__() is None

    assert "tokenizer_unavailable" in caplog.text
    assert "OSError" in caplog.text


async def test_a_slow_tokenizer_load_does_not_hold_startup_up(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(tokens_module, "load_encoding", lambda: time.sleep(0.5))

    with caplog.at_level(logging.WARNING, logger="gateway.limits"):
        started = time.perf_counter()
        assert await tokens_module.warm_up(timeout_s=0.05) is None

    assert time.perf_counter() - started < 0.4
    assert "TimeoutError" in caplog.text


# --- reserving --------------------------------------------------------------------------------


class FakeLimiter(RateLimiter):
    """Admits whatever fits in ``tokens``; records each adjustment instead of sending it."""

    def __init__(self, tokens: int = 1000, *, fail: bool = False, delay_s: float = 0) -> None:
        super().__init__(client=None)  # type: ignore[arg-type]  # never reaches Redis
        self.tokens = tokens
        self.costs: list[int] = []
        self.adjusted: list[int] = []
        self.fail = fail
        self.delay_s = delay_s

    async def acquire(self, bucket: Bucket, cost: int = 1) -> Decision:
        self.costs.append(cost)
        allowed = cost <= self.tokens
        if allowed:
            self.tokens -= cost
        return Decision(allowed, bucket.capacity, self.tokens, 0 if allowed else 1.5, 0)

    async def adjust(self, bucket: Bucket, delta: int) -> int:
        await asyncio.sleep(self.delay_s)
        if self.fail:
            raise RedisConnectionError("redis is down")
        self.adjusted.append(delta)
        self.tokens += delta
        return self.tokens


BUCKET = Bucket(key="rl:k:tok", capacity=500, refill_per_s=0.001)


def test_a_key_token_bucket_holds_a_minute_of_tokens() -> None:
    key_id = uuid.UUID(int=7)

    bucket = Bucket.tokens_per_minute(key_id, 120_000)

    assert bucket == Bucket(key=f"rl:{key_id}:tok", capacity=120_000, refill_per_s=2000.0)


async def test_a_reservation_takes_the_estimate() -> None:
    limiter = FakeLimiter()

    decision, reservation = await limiter.reserve(BUCKET, 300)

    assert decision.allowed
    assert reservation is not None
    assert reservation.reserved == 300
    assert limiter.costs == [300]


async def test_a_refused_reservation_has_nothing_to_settle() -> None:
    limiter = FakeLimiter(tokens=100)

    decision, reservation = await limiter.reserve(BUCKET, 300)

    assert not decision.allowed
    assert decision.retry_after_s == 1.5
    assert reservation is None


async def test_a_request_bigger_than_the_bucket_reserves_the_whole_bucket() -> None:
    limiter = FakeLimiter()

    _, reservation = await limiter.reserve(BUCKET, 10_000)

    assert reservation is not None
    assert reservation.reserved == BUCKET.capacity  # not refused forever


# --- settling ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("used", "delta"),
    [
        (120, 180),  # used less than reserved: the rest comes back
        (450, -150),  # used more: the overrun is taken too
        (0, 300),  # failed before any output: all of it comes back
    ],
)
async def test_settling_charges_exactly_what_was_used(used: int, delta: int) -> None:
    limiter = FakeLimiter()
    _, reservation = await limiter.reserve(BUCKET, 300)
    assert reservation is not None

    await reservation.settle(used)

    assert limiter.adjusted == [delta]
    assert limiter.tokens == 1000 - used  # reserve, then settle: net, the real usage


async def test_an_exact_estimate_needs_no_round_trip() -> None:
    limiter = FakeLimiter()
    reservation = TokenReservation(limiter, BUCKET, 300)

    await reservation.settle(300)

    assert limiter.adjusted == []


async def test_only_the_first_settlement_counts() -> None:
    limiter = FakeLimiter()
    reservation = TokenReservation(limiter, BUCKET, 300)

    await reservation.settle(100)
    await reservation.settle(0)

    assert limiter.adjusted == [200]


async def test_a_settlement_redis_refuses_is_logged_not_raised(
    caplog: pytest.LogCaptureFixture,
) -> None:
    reservation = TokenReservation(FakeLimiter(fail=True), BUCKET, 300)

    with caplog.at_level(logging.WARNING, logger="gateway.limits"):
        await reservation.settle(100)  # the request was served: it must not fail now

    assert "token_settle_failed" in caplog.text
    assert "ConnectionError" in caplog.text


async def test_a_cancelled_request_still_settles() -> None:
    limiter = FakeLimiter(delay_s=0.05)
    reservation = TokenReservation(limiter, BUCKET, 300)

    settling = asyncio.create_task(reservation.settle(0))
    await asyncio.sleep(0.01)  # the adjustment is under way
    settling.cancel()  # the client left
    with pytest.raises(asyncio.CancelledError):
        await settling
    await asyncio.sleep(0.1)

    assert limiter.adjusted == [300]


def test_the_adjust_script_ships_with_the_package() -> None:
    assert "redis.call('TIME')" in TOKEN_ADJUST.source
