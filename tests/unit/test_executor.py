"""The attempt loop with fake providers: which attempts run, in what order, what is
recorded, and when it stops. Backoff sleeps are recorded, never real."""

import asyncio
import inspect
import random
from collections.abc import AsyncIterator
from typing import Any

import pytest

from gateway.core.context import RequestContext
from gateway.core.deadline import Deadline
from gateway.core.errors import AllProvidersUnavailableError
from gateway.domain import (
    ChatChunk,
    ChatRequest,
    ChatResult,
    ErrorCategory,
    FinishReason,
    ProviderError,
    Usage,
)
from gateway.domain.chat import Message, Role, TextPart
from gateway.providers import CallTimeouts
from gateway.resilience import executor as executor_module
from gateway.resilience.backoff import Backoff
from gateway.resilience.breaker import BreakerRegistry, BreakerState
from gateway.resilience.bulkhead import Bulkheads
from gateway.resilience.executor import Executor
from gateway.resilience.retry_budget import RetryBudgets
from gateway.routing.config import BreakerConfig, BulkheadConfig, Candidate, RetryConfig
from tests.fakes import FakeClock, FakeProvider

REQUEST = ChatRequest(model="fast", messages=(Message(role=Role.USER, content=(TextPart("hi"),)),))


def server_error(provider: str = "p", status: int = 500) -> ProviderError:
    return ProviderError(ErrorCategory.SERVER, "down", provider=provider, status=status)


class Scripted(FakeProvider):
    """Each call takes the next outcome: a ``ProviderError`` to raise, or success.
    When the script runs out, the last outcome repeats."""

    def __init__(self, name: str, *outcomes: ProviderError | None) -> None:
        super().__init__(name=name)
        self.outcomes = list(outcomes) or [None]

    def _next(self) -> ProviderError | None:
        return self.outcomes.pop(0) if len(self.outcomes) > 1 else self.outcomes[0]

    async def complete(
        self, request: ChatRequest, *, model: str, timeouts: CallTimeouts | None = None
    ) -> ChatResult:
        self.calls.append((request, model))
        outcome = self._next()
        if outcome is not None:
            raise outcome
        return ChatResult(
            model=model, content=self.name, finish_reason=FinishReason.STOP, usage=Usage(1, 1)
        )

    async def stream(
        self, request: ChatRequest, *, model: str, timeouts: CallTimeouts | None = None
    ) -> AsyncIterator[ChatChunk]:
        self.calls.append((request, model))
        outcome = self._next()
        try:
            if outcome is not None:
                raise outcome
            yield ChatChunk(content=self.name)
            yield ChatChunk(finish_reason=FinishReason.STOP)
        finally:
            self.closed += 1


class Sleeps:
    def __init__(self) -> None:
        self.slept: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.slept.append(seconds)


def candidates(*providers: str) -> list[Candidate]:
    return [Candidate(provider=name, model=f"{name}-model") for name in providers]


def build(
    *providers: FakeProvider,
    max_attempts: int = 3,
    base_s: float = 0.1,
    cap_s: float = 1.0,
    rng: random.Random | None = None,
    breakers: BreakerRegistry | None = None,
    budgets: RetryBudgets | None = None,
    bulkheads: Bulkheads | None = None,
) -> tuple[Executor, RequestContext, Sleeps]:
    sleeps = Sleeps()
    context = RequestContext(request_id="r1")
    retry = RetryConfig(max_attempts=max_attempts, base_s=base_s, cap_s=cap_s)
    backoff = Backoff(base_s=base_s, cap_s=cap_s, rng=rng or random.Random(0), sleep=sleeps)
    executor = Executor(
        {p.name: p for p in providers},
        retry,
        backoff=backoff,
        context=context,
        breakers=breakers,
        budgets=budgets,
        bulkheads=bulkheads,
    )
    return executor, context, sleeps


def trail(context: RequestContext) -> list[tuple[str, str, str | None, str | None, str | None]]:
    return [(r.provider, r.outcome, r.action, r.reason, r.limit) for r in context.attempt_log]


def deadline() -> Deadline:
    return Deadline.after(60)


# --- non-streamed --------------------------------------------------------------------------------


async def test_first_success_is_returned() -> None:
    primary = Scripted("primary")
    executor, context, sleeps = build(primary, Scripted("backup"))

    result = await executor.complete(REQUEST, candidates("primary", "backup"), deadline())

    assert result.content == "primary"
    assert executor.served_by == candidates("primary")[0]
    assert (context.attempts, context.fallback_used, sleeps.slept) == (1, False, [])
    assert trail(context) == [("primary", "ok", None, None, None)]


async def test_a_transient_failure_is_retried_after_a_backoff() -> None:
    primary = Scripted("primary", server_error(), None)
    executor, context, sleeps = build(primary, max_attempts=3)

    result = await executor.complete(REQUEST, candidates("primary"), deadline())

    assert result.content == "primary"
    assert len(sleeps.slept) == 1 and 0 <= sleeps.slept[0] <= 0.1  # first window: base_s
    assert context.fallback_used is False
    assert trail(context) == [
        ("primary", "server", "retry", "server_error", None),
        ("primary", "ok", None, None, None),
    ]


async def test_retries_leave_an_attempt_for_each_fallback() -> None:
    executor, context, _ = build(
        Scripted("primary", server_error()), Scripted("backup"), max_attempts=3
    )

    result = await executor.complete(REQUEST, candidates("primary", "backup"), deadline())

    assert result.content == "backup"
    assert context.fallback_used is True
    assert trail(context) == [
        ("primary", "server", "retry", "server_error", None),
        ("primary", "server", "fallback", "server_error", "attempts"),
        ("backup", "ok", None, None, None),
    ]


async def test_more_candidates_than_attempts_means_no_retries() -> None:
    providers = [Scripted(name, server_error()) for name in ("a", "b", "c", "d")]
    executor, context, sleeps = build(*providers, max_attempts=3)

    with pytest.raises(ProviderError):
        await executor.complete(REQUEST, candidates("a", "b", "c", "d"), deadline())

    assert [r.provider for r in context.attempt_log] == ["a", "b", "c"]
    assert sleeps.slept == []
    assert providers[3].calls == []
    assert trail(context)[-1] == ("c", "server", "fail", "server_error", "attempts")


async def test_a_fallback_decision_skips_the_retry() -> None:
    auth = ProviderError(ErrorCategory.AUTH, "bad key", provider="primary", status=401)
    executor, context, sleeps = build(Scripted("primary", auth), Scripted("backup"))

    result = await executor.complete(REQUEST, candidates("primary", "backup"), deadline())

    assert result.content == "backup"
    assert sleeps.slept == []
    assert trail(context)[0] == ("primary", "auth", "fallback", "provider_auth", None)


async def test_a_fatal_error_stops_at_once() -> None:
    bad = ProviderError(ErrorCategory.BAD_REQUEST, "too long", provider="primary", status=400)
    backup = Scripted("backup")
    executor, context, _ = build(Scripted("primary", bad), backup)

    with pytest.raises(ProviderError) as info:
        await executor.complete(REQUEST, candidates("primary", "backup"), deadline())

    assert info.value is bad
    assert backup.calls == []
    assert executor.served_by is None
    assert trail(context) == [("primary", "bad_request", "fail", "bad_request", None)]


async def test_when_all_fail_the_last_error_is_raised() -> None:
    last = server_error("backup", 503)
    executor, context, _ = build(
        Scripted("primary", server_error("primary")), Scripted("backup", last)
    )

    with pytest.raises(ProviderError) as info:
        await executor.complete(REQUEST, candidates("primary", "backup"), deadline())

    assert info.value is last
    assert context.attempts == 3
    assert trail(context)[-1] == ("backup", "server", "fail", "server_error", "attempts")


async def test_a_fallback_with_none_left_fails() -> None:
    auth = ProviderError(ErrorCategory.AUTH, "bad key", provider="only", status=401)
    executor, context, _ = build(Scripted("only", auth))

    with pytest.raises(ProviderError):
        await executor.complete(REQUEST, candidates("only"), deadline())

    assert trail(context) == [("only", "auth", "fail", "provider_auth", "candidates")]


async def test_one_attempt_means_one_call() -> None:
    backup = Scripted("backup")
    executor, context, _ = build(Scripted("primary", server_error()), backup, max_attempts=1)

    with pytest.raises(ProviderError):
        await executor.complete(REQUEST, candidates("primary", "backup"), deadline())

    assert backup.calls == []
    assert trail(context) == [("primary", "server", "fail", "server_error", "attempts")]


async def test_retry_after_is_waited_for() -> None:
    limited = ProviderError(
        ErrorCategory.RATE_LIMITED, "slow down", provider="primary", status=429, retry_after_s=0.8
    )
    executor, _, sleeps = build(Scripted("primary", limited, None), cap_s=1.0)

    await executor.complete(REQUEST, candidates("primary"), deadline())

    assert sleeps.slept and sleeps.slept[0] >= 0.8


class MaxJitter(random.Random):
    """Always the top of the backoff window."""

    def uniform(self, a: float, b: float) -> float:
        return b


async def test_a_retry_whose_wait_misses_the_deadline_becomes_a_fallback() -> None:
    clock = FakeClock()
    executor, context, sleeps = build(
        Scripted("primary", server_error()),
        Scripted("backup"),
        base_s=5,
        cap_s=5,
        rng=MaxJitter(),
    )

    result = await executor.complete(
        REQUEST, candidates("primary", "backup"), Deadline.after(3, clock=clock)
    )

    assert result.content == "backup"
    assert sleeps.slept == []
    assert trail(context)[0] == ("primary", "server", "fallback", "server_error", "deadline")


async def test_no_time_left_ends_the_loop() -> None:
    clock = FakeClock()
    backup = Scripted("backup")

    class Slow(Scripted):
        async def complete(
            self, request: ChatRequest, *, model: str, timeouts: CallTimeouts | None = None
        ) -> ChatResult:
            clock.advance(10)  # the attempt uses up the whole deadline, then fails
            return await super().complete(request, model=model, timeouts=timeouts)

    executor, context, _ = build(Slow("primary", server_error()), backup)

    with pytest.raises(ProviderError):
        await executor.complete(
            REQUEST, candidates("primary", "backup"), Deadline.after(5, clock=clock)
        )

    assert backup.calls == []
    assert trail(context) == [("primary", "server", "fail", "deadline_exceeded", None)]


async def test_attempt_durations_come_from_the_clock() -> None:
    clock = FakeClock()

    class Timed(Scripted):
        async def complete(
            self, request: ChatRequest, *, model: str, timeouts: CallTimeouts | None = None
        ) -> ChatResult:
            clock.advance(0.25)
            return await super().complete(request, model=model, timeouts=timeouts)

    context = RequestContext(request_id="r1")
    executor = Executor({"p": Timed("p")}, RetryConfig(), clock=clock, context=context)

    await executor.complete(REQUEST, candidates("p"), deadline())

    assert context.attempt_log[0].duration_ms == 250.0


async def test_works_without_a_request_context() -> None:
    executor = Executor(
        {"p": Scripted("p", server_error(), None)},
        RetryConfig(base_s=0.001, cap_s=0.001),
    )
    result = await executor.complete(REQUEST, candidates("p"), deadline())
    assert result.content == "p"


async def test_no_candidates_is_a_bug() -> None:
    executor, _, _ = build()
    with pytest.raises(ValueError, match="at least one candidate"):
        await executor.complete(REQUEST, [], deadline())


# --- streamed ------------------------------------------------------------------------------------


async def collect(chunks: AsyncIterator[ChatChunk]) -> list[str]:
    return [chunk.content async for chunk in chunks if chunk.content]


async def test_a_stream_falls_back_before_the_first_chunk() -> None:
    primary = Scripted("primary", server_error())
    executor, context, _ = build(primary, Scripted("backup"))

    received = await collect(executor.stream(REQUEST, candidates("primary", "backup"), deadline()))

    assert received == ["backup"]
    assert executor.served_by == candidates("backup")[0]
    assert context.fallback_used is True
    assert primary.closed == 2  # both failed streams were closed


class CutsAfterFirst(Scripted):
    async def stream(
        self, request: ChatRequest, *, model: str, timeouts: CallTimeouts | None = None
    ) -> AsyncIterator[ChatChunk]:
        self.calls.append((request, model))
        try:
            yield ChatChunk(content="partial")
            raise server_error(self.name)
        finally:
            self.closed += 1


async def test_after_the_first_chunk_there_is_no_fallback() -> None:
    backup = Scripted("backup")
    executor, context, _ = build(CutsAfterFirst("primary"), backup)
    chunks = executor.stream(REQUEST, candidates("primary", "backup"), deadline())

    assert (await anext(chunks)).content == "partial"
    with pytest.raises(ProviderError):
        await anext(chunks)

    assert backup.calls == []
    assert context.attempts == 1
    assert context.fallback_used is False
    # Logged "ok" at the first chunk, then corrected when the stream was cut.
    assert trail(context) == [("primary", "server", "fail", "after_first_token", None)]


class RecordingLog:
    """Stands in for the executor's logger: the structlog config is global and cached,
    so capturing through it would depend on which tests ran first."""

    def __init__(self) -> None:
        self.events: list[tuple[str, str, dict[str, Any]]] = []

    def warning(self, event: str, **fields: Any) -> None:
        self.events.append(("warning", event, fields))

    def info(self, event: str, **fields: Any) -> None:
        self.events.append(("info", event, fields))


async def test_a_stream_cut_is_logged_with_how_far_it_got(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded = RecordingLog()
    monkeypatch.setattr(executor_module, "log", recorded)
    executor, _, _ = build(CutsAfterFirst("primary"), Scripted("backup"))
    chunks = executor.stream(REQUEST, candidates("primary", "backup"), deadline())
    await anext(chunks)

    with pytest.raises(ProviderError):
        await anext(chunks)

    [(level, _, cut)] = [e for e in recorded.events if e[1] == "upstream_stream_cut"]
    assert level == "warning"
    assert cut["provider"] == "primary"
    assert cut["category"] == "server"
    assert cut["chunks_received"] == 1
    assert (cut["action"], cut["reason"]) == ("fail", "after_first_token")


async def test_a_stream_cut_without_a_context_still_raises() -> None:
    executor = Executor({"p": CutsAfterFirst("p")}, RetryConfig())
    chunks = executor.stream(REQUEST, candidates("p"), deadline())
    await anext(chunks)
    with pytest.raises(ProviderError):
        await anext(chunks)


async def test_an_empty_stream_ends_quietly() -> None:
    class Empty(Scripted):
        async def stream(
            self, request: ChatRequest, *, model: str, timeouts: CallTimeouts | None = None
        ) -> AsyncIterator[ChatChunk]:
            return
            yield  # makes this a generator

    executor, _, _ = build(Empty("p"))
    assert await collect(executor.stream(REQUEST, candidates("p"), deadline())) == []
    assert executor.served_by is not None


async def test_a_stream_closed_early_closes_the_provider() -> None:
    primary = Scripted("primary")
    executor, _, _ = build(primary)
    chunks = executor.stream(REQUEST, candidates("primary"), deadline())

    await anext(chunks)
    await chunks.aclose()  # type: ignore[attr-defined]

    assert primary.closed == 1


async def test_cancelling_the_wait_for_the_first_chunk_closes_the_provider() -> None:
    started = asyncio.Event()
    generators: list[AsyncIterator[ChatChunk]] = []

    class Stalls(Scripted):
        def stream(
            self, request: ChatRequest, *, model: str, timeouts: CallTimeouts | None = None
        ) -> AsyncIterator[ChatChunk]:
            generators.append(self._stall())
            return generators[-1]

        async def _stall(self) -> AsyncIterator[ChatChunk]:
            started.set()
            await asyncio.sleep(60)
            yield ChatChunk(content="never")

    executor, _, _ = build(Stalls("p"))
    chunks = executor.stream(REQUEST, candidates("p"), deadline())

    async def first() -> ChatChunk:
        return await anext(chunks)

    waiting = asyncio.create_task(first())
    await started.wait()

    waiting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiting

    [generator] = generators
    assert inspect.getasyncgenstate(generator) == inspect.AGEN_CLOSED  # type: ignore[arg-type]


async def test_streaming_retries_the_same_candidate_too() -> None:
    primary = Scripted("primary", server_error(), None)
    executor, context, sleeps = build(primary)

    received = await collect(executor.stream(REQUEST, candidates("primary"), deadline()))

    assert received == ["primary"]
    assert len(sleeps.slept) == 1
    assert [r.outcome for r in context.attempt_log] == ["server", "ok"]


# --- circuit breakers ----------------------------------------------------------------------------

# Opens on the first failure (1 of 1 is over 50%), so a test trips it with one call.
TRIGGER_HAPPY = BreakerConfig(window=1, min_calls=1, cooldown_s=10, half_open_probes=1)


def registry(config: BreakerConfig = TRIGGER_HAPPY) -> tuple[BreakerRegistry, FakeClock]:
    clock = FakeClock()
    return BreakerRegistry(config, clock=clock), clock


def open_breaker(breakers: BreakerRegistry, provider: str) -> None:
    breaker = breakers.get(provider, f"{provider}-model")
    permit = breaker.try_acquire()
    assert permit is not None
    breaker.record_failure(permit)
    assert breaker.state is BreakerState.OPEN


def half_open_breaker(breakers: BreakerRegistry, clock: FakeClock, provider: str) -> None:
    open_breaker(breakers, provider)
    clock.advance(10)


def breaker_state(breakers: BreakerRegistry, provider: str) -> BreakerState:
    return breakers.get(provider, f"{provider}-model").state


async def test_an_open_breaker_is_skipped_without_using_an_attempt() -> None:
    breakers, _ = registry()
    open_breaker(breakers, "primary")
    primary = Scripted("primary")
    executor, context, _ = build(primary, Scripted("backup"), breakers=breakers)

    result = await executor.complete(REQUEST, candidates("primary", "backup"), deadline())

    assert result.content == "backup"
    assert primary.calls == []
    assert context.attempts == 1
    assert context.fallback_used is True  # the first choice wasn't the one that served
    assert trail(context) == [
        ("primary", "skipped", "fallback", "breaker_open", None),
        ("backup", "ok", None, None, None),
    ]
    assert [r.breaker for r in context.attempt_log] == ["open", "closed"]


async def test_failures_are_reported_until_the_breaker_opens() -> None:
    breakers, _ = registry(BreakerConfig(window=2, min_calls=2, cooldown_s=10))
    primary = Scripted("primary", server_error())
    executor, _, _ = build(primary, Scripted("backup"), breakers=breakers)

    # First request: the primary fails, is retried, fails again: two failures, open.
    await executor.complete(REQUEST, candidates("primary", "backup"), deadline())
    assert len(primary.calls) == 2
    assert breaker_state(breakers, "primary") is BreakerState.OPEN

    # Later requests go straight to the backup.
    executor, context, _ = build(primary, Scripted("backup"), breakers=breakers)
    result = await executor.complete(REQUEST, candidates("primary", "backup"), deadline())
    assert result.content == "backup"
    assert len(primary.calls) == 2
    assert context.attempts == 1


async def test_successes_are_reported_too() -> None:
    breakers, clock = registry()
    half_open_breaker(breakers, clock, "primary")
    executor, _, _ = build(Scripted("primary"), breakers=breakers)

    await executor.complete(REQUEST, candidates("primary"), deadline())

    assert breaker_state(breakers, "primary") is BreakerState.CLOSED  # the probe passed


async def test_a_retry_is_skipped_if_the_failure_opened_the_breaker() -> None:
    breakers, _ = registry()
    primary = Scripted("primary", server_error())
    executor, context, sleeps = build(primary, Scripted("backup"), breakers=breakers)

    result = await executor.complete(REQUEST, candidates("primary", "backup"), deadline())

    assert result.content == "backup"
    assert len(primary.calls) == 1
    assert len(sleeps.slept) == 1  # the backoff ran before the breaker was asked again
    assert trail(context) == [
        ("primary", "server", "retry", "server_error", None),
        ("primary", "skipped", "fallback", "breaker_open", None),
        ("backup", "ok", None, None, None),
    ]


async def test_skips_after_a_failure_end_with_that_failure() -> None:
    breakers, _ = registry()
    error = server_error()
    executor, context, _ = build(Scripted("primary", error), breakers=breakers)

    with pytest.raises(ProviderError) as raised:
        await executor.complete(REQUEST, candidates("primary"), deadline())

    assert raised.value is error  # a 502 says more than "unavailable"
    assert [r.outcome for r in context.attempt_log] == ["server", "skipped"]
    assert context.attempt_log[-1].action == "fail"


async def test_all_open_fails_at_once_with_the_soonest_cooldown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded = RecordingLog()
    monkeypatch.setattr(executor_module, "log", recorded)
    breakers, clock = registry()
    open_breaker(breakers, "backup")
    clock.advance(4)
    open_breaker(breakers, "primary")
    primary, backup = Scripted("primary"), Scripted("backup")
    executor, context, _ = build(primary, backup, breakers=breakers)

    with pytest.raises(AllProvidersUnavailableError) as raised:
        await executor.complete(REQUEST, candidates("primary", "backup"), deadline())

    assert raised.value.retry_after_s == 6  # the backup's cooldown ends first
    assert primary.calls == backup.calls == []
    assert context.attempts == 0
    assert [e[1] for e in recorded.events] == ["attempt_skipped", "attempt_skipped"]
    assert recorded.events[1] == (
        "info",
        "attempt_skipped",
        {
            "provider": "backup",
            "model": "backup-model",
            "reason": "breaker_open",
            "breaker": "open",
            "action": "fail",
        },
    )


async def test_busy_half_open_breakers_give_no_retry_after() -> None:
    breakers, clock = registry()
    half_open_breaker(breakers, clock, "primary")
    assert breakers.get("primary", "primary-model").try_acquire() is not None  # the probe
    executor, context, _ = build(Scripted("primary"), breakers=breakers)

    with pytest.raises(AllProvidersUnavailableError) as raised:
        await executor.complete(REQUEST, candidates("primary"), deadline())

    assert raised.value.retry_after_s is None  # nothing to wait for: a probe is out
    assert trail(context) == [("primary", "skipped", "fail", "breaker_half_open", None)]


async def test_failed_attempts_log_the_breaker_state(monkeypatch: pytest.MonkeyPatch) -> None:
    recorded = RecordingLog()
    monkeypatch.setattr(executor_module, "log", recorded)
    breakers, _ = registry()
    executor, _, _ = build(Scripted("primary", server_error()), Scripted("b"), breakers=breakers)

    await executor.complete(REQUEST, candidates("primary", "b"), deadline())

    [failed] = [fields for _, event, fields in recorded.events if event == "attempt_failed"]
    assert failed["breaker"] == "closed"


async def test_skipping_works_without_a_request_context() -> None:
    breakers, _ = registry()
    open_breaker(breakers, "p")
    executor = Executor({"p": Scripted("p")}, RetryConfig(), breakers=breakers)

    with pytest.raises(AllProvidersUnavailableError):
        await executor.complete(REQUEST, candidates("p"), deadline())


async def test_a_stream_reports_success_when_it_completes() -> None:
    breakers, clock = registry()
    half_open_breaker(breakers, clock, "p")
    executor, _, _ = build(Scripted("p"), breakers=breakers)
    chunks = executor.stream(REQUEST, candidates("p"), deadline())

    await anext(chunks)
    assert breaker_state(breakers, "p") is BreakerState.HALF_OPEN  # not decided yet
    await collect(chunks)
    assert breaker_state(breakers, "p") is BreakerState.CLOSED


async def test_a_stream_cut_counts_as_a_failure() -> None:
    breakers, _ = registry()
    executor, _, _ = build(CutsAfterFirst("p"), breakers=breakers)

    with pytest.raises(ProviderError):
        await collect(executor.stream(REQUEST, candidates("p"), deadline()))

    assert breaker_state(breakers, "p") is BreakerState.OPEN


async def test_a_stream_the_client_leaves_says_nothing_about_the_provider() -> None:
    breakers, clock = registry()
    half_open_breaker(breakers, clock, "p")
    executor, _, _ = build(Scripted("p"), breakers=breakers)
    chunks = executor.stream(REQUEST, candidates("p"), deadline())

    await anext(chunks)
    await chunks.aclose()  # type: ignore[attr-defined]

    # Still half-open, and the probe slot is free again.
    assert breaker_state(breakers, "p") is BreakerState.HALF_OPEN
    assert breakers.get("p", "p-model").try_acquire() is not None


async def test_cancelling_an_attempt_frees_its_probe_slot() -> None:
    breakers, clock = registry()
    half_open_breaker(breakers, clock, "p")
    started = asyncio.Event()

    class Hangs(Scripted):
        async def complete(
            self, request: ChatRequest, *, model: str, timeouts: CallTimeouts | None = None
        ) -> ChatResult:
            started.set()
            await asyncio.sleep(60)
            raise AssertionError("not reached")  # pragma: no cover

    executor, _, _ = build(Hangs("p"), breakers=breakers)
    waiting = asyncio.create_task(executor.complete(REQUEST, candidates("p"), deadline()))
    await started.wait()

    waiting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiting

    assert breaker_state(breakers, "p") is BreakerState.HALF_OPEN
    assert breakers.get("p", "p-model").try_acquire() is not None


# --- retry budget --------------------------------------------------------------------------------


def budgets(*, ratio: float = 0.1, floor: int = 0, window_s: float = 10.0) -> RetryBudgets:
    config = RetryConfig(budget_ratio=ratio, budget_floor=floor, budget_window_s=window_s)
    return RetryBudgets(config, clock=FakeClock())


async def test_a_spent_budget_turns_a_retry_into_a_fallback() -> None:
    primary = Scripted("primary", server_error(), None)
    executor, context, sleeps = build(primary, Scripted("backup"), budgets=budgets(floor=0))

    result = await executor.complete(REQUEST, candidates("primary", "backup"), deadline())

    assert result.content == "backup"
    assert len(primary.calls) == 1
    assert sleeps.slept == []
    assert trail(context)[0] == ("primary", "server", "fallback", "server_error", "budget")


async def test_a_spent_budget_on_the_last_candidate_fails() -> None:
    error = server_error()
    executor, context, _ = build(Scripted("primary", error), budgets=budgets(floor=0))

    with pytest.raises(ProviderError) as info:
        await executor.complete(REQUEST, candidates("primary"), deadline())

    assert info.value is error
    assert trail(context) == [("primary", "server", "fail", "server_error", "budget")]


async def test_the_floor_pays_for_retries_when_traffic_is_quiet() -> None:
    primary = Scripted("primary", server_error(), None)
    executor, context, _ = build(primary, budgets=budgets(floor=1))

    result = await executor.complete(REQUEST, candidates("primary"), deadline())

    assert result.content == "primary"
    assert [r.outcome for r in context.attempt_log] == ["server", "ok"]


async def test_first_attempts_earn_retries() -> None:
    shared = budgets(ratio=0.5, floor=0)
    healthy = Scripted("primary")
    for _ in range(2):  # two first attempts: 2 x 0.5 = one retry earned
        executor, _, _ = build(healthy, budgets=shared)
        await executor.complete(REQUEST, candidates("primary"), deadline())

    flaky = Scripted("primary", server_error(), None)
    executor, context, _ = build(flaky, budgets=shared)
    await executor.complete(REQUEST, candidates("primary"), deadline())

    # The third request's first attempt earned another 0.5, so 0.5 is left after the retry.
    assert [r.outcome for r in context.attempt_log] == ["server", "ok"]
    assert shared.get("primary").balance() == pytest.approx(0.5)


async def test_a_fallback_spends_nothing_and_earns_for_its_own_provider() -> None:
    shared = budgets(ratio=0.5, floor=0)
    auth = ProviderError(ErrorCategory.AUTH, "bad key", provider="primary", status=401)
    executor, _, _ = build(Scripted("primary", auth), Scripted("backup"), budgets=shared)

    await executor.complete(REQUEST, candidates("primary", "backup"), deadline())

    assert shared.get("primary").balance() == pytest.approx(0.5)
    assert shared.get("backup").balance() == pytest.approx(0.5)


async def test_budgets_are_per_provider() -> None:
    shared = budgets(ratio=0, floor=1)
    for provider in ("a", "b"):  # each provider's one floor retry, used once
        executor, context, _ = build(Scripted(provider, server_error(), None), budgets=shared)
        await executor.complete(REQUEST, candidates(provider), deadline())
        assert [r.outcome for r in context.attempt_log] == ["server", "ok"]


async def test_streams_spend_the_budget_too() -> None:
    executor, context, _ = build(
        Scripted("primary", server_error(), None), Scripted("backup"), budgets=budgets(floor=0)
    )

    assert await collect(executor.stream(REQUEST, candidates("primary", "backup"), deadline())) == [
        "backup"
    ]
    assert trail(context)[0] == ("primary", "server", "fallback", "server_error", "budget")


async def test_a_retry_lost_to_the_deadline_spends_no_budget() -> None:
    shared = budgets(floor=1)
    executor, context, _ = build(
        Scripted("primary", server_error()), base_s=5, cap_s=5, rng=MaxJitter(), budgets=shared
    )

    with pytest.raises(ProviderError):
        await executor.complete(
            REQUEST, candidates("primary"), Deadline.after(3, clock=FakeClock())
        )

    assert context.attempt_log[0].limit == "deadline"
    assert shared.get("primary").balance() == pytest.approx(1.1)


async def test_retries_add_at_most_the_budget_during_an_outage() -> None:
    """1,000 requests against a provider that always fails: the upstream calls stay
    within (1 + ratio) x requests + floor, though each request may make 3."""
    requests, ratio, floor = 1_000, 0.1, 10
    shared = budgets(ratio=ratio, floor=floor)
    down = Scripted("primary", server_error())

    for _ in range(requests):
        executor, _, _ = build(down, max_attempts=3, budgets=shared)
        with pytest.raises(ProviderError):
            await executor.complete(REQUEST, candidates("primary"), deadline())

    assert len(down.calls) <= (1 + ratio) * requests + floor
    assert len(down.calls) == requests + 110  # every token was used: retries still happen


# --- bulkheads -----------------------------------------------------------------------------------


def bulkheads(size: int = 1, max_wait_s: float = 0) -> Bulkheads:
    return Bulkheads(BulkheadConfig(max_concurrent=size, max_wait_s=max_wait_s))


async def fill(shared: Bulkheads, provider: str) -> None:
    bulkhead = shared.get(provider)
    while await bulkhead.try_acquire(max_wait_s=0):
        pass


async def test_a_full_bulkhead_is_skipped_without_using_an_attempt() -> None:
    shared = bulkheads()
    await fill(shared, "primary")
    primary = Scripted("primary")
    executor, context, _ = build(primary, Scripted("backup"), bulkheads=shared)

    result = await executor.complete(REQUEST, candidates("primary", "backup"), deadline())

    assert result.content == "backup"
    assert primary.calls == []
    assert (context.attempts, context.fallback_used) == (1, True)
    assert trail(context) == [
        ("primary", "skipped", "fallback", "bulkhead_full", None),
        ("backup", "ok", None, None, None),
    ]
    assert context.attempt_log[0].breaker is None  # no breakers in this executor


async def test_a_slot_is_held_for_the_call_and_given_back() -> None:
    shared = bulkheads(size=1)
    seen: list[int] = []

    class Watches(Scripted):
        async def complete(
            self, request: ChatRequest, *, model: str, timeouts: CallTimeouts | None = None
        ) -> ChatResult:
            seen.append(shared.get("p").in_use)
            return await super().complete(request, model=model, timeouts=timeouts)

    executor, _, _ = build(Watches("p"), bulkheads=shared)
    await executor.complete(REQUEST, candidates("p"), deadline())

    assert seen == [1]
    assert shared.in_use() == {"p": 0}


async def test_the_slot_is_given_back_before_the_backoff() -> None:
    shared = bulkheads(size=1)
    during_backoff: list[int] = []

    async def sleep(seconds: float) -> None:
        during_backoff.append(shared.get("p").in_use)

    executor = Executor(
        {"p": Scripted("p", server_error(), None)},
        RetryConfig(),
        backoff=Backoff(base_s=0.1, cap_s=1, rng=random.Random(0), sleep=sleep),
        bulkheads=shared,
    )
    await executor.complete(REQUEST, candidates("p"), deadline())

    # A provider failing slowly shouldn't hold its slots through our own waiting.
    assert during_backoff == [0]
    assert shared.in_use() == {"p": 0}


async def test_a_stream_holds_its_slot_until_it_ends() -> None:
    shared = bulkheads(size=1)
    executor, _, _ = build(Scripted("p"), bulkheads=shared)
    chunks = executor.stream(REQUEST, candidates("p"), deadline())

    await anext(chunks)
    assert shared.in_use() == {"p": 1}
    assert await collect(chunks) == []
    assert shared.in_use() == {"p": 0}


async def test_a_stream_the_client_leaves_gives_its_slot_back() -> None:
    shared = bulkheads(size=1)
    executor, _, _ = build(Scripted("p"), bulkheads=shared)
    chunks = executor.stream(REQUEST, candidates("p"), deadline())

    await anext(chunks)
    await chunks.aclose()  # type: ignore[attr-defined]

    assert shared.in_use() == {"p": 0}


async def test_a_cancelled_call_gives_its_slot_back() -> None:
    shared = bulkheads(size=1)
    started = asyncio.Event()

    class Hangs(Scripted):
        async def complete(
            self, request: ChatRequest, *, model: str, timeouts: CallTimeouts | None = None
        ) -> ChatResult:
            started.set()
            await asyncio.sleep(60)
            raise AssertionError("not reached")  # pragma: no cover

    executor, _, _ = build(Hangs("p"), bulkheads=shared)
    waiting = asyncio.create_task(executor.complete(REQUEST, candidates("p"), deadline()))
    await started.wait()
    assert shared.in_use() == {"p": 1}

    waiting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiting
    assert shared.in_use() == {"p": 0}


async def test_a_full_bulkhead_gives_the_breaker_probe_back() -> None:
    breakers, clock = registry()
    half_open_breaker(breakers, clock, "primary")
    shared = bulkheads()
    await fill(shared, "primary")
    executor, context, _ = build(
        Scripted("primary"), Scripted("backup"), breakers=breakers, bulkheads=shared
    )

    await executor.complete(REQUEST, candidates("primary", "backup"), deadline())

    assert context.attempt_log[0].breaker == "half_open"
    assert context.attempt_log[0].reason == "bulkhead_full"
    # No call was made, so the probe is free for the next request to use.
    assert breakers.get("primary", "primary-model").try_acquire() is not None


async def test_cancelled_while_waiting_for_a_slot_gives_the_probe_back() -> None:
    breakers, clock = registry()
    half_open_breaker(breakers, clock, "p")
    shared = bulkheads(max_wait_s=60)
    await fill(shared, "p")
    executor, _, _ = build(Scripted("p"), breakers=breakers, bulkheads=shared)

    waiting = asyncio.create_task(executor.complete(REQUEST, candidates("p"), deadline()))
    await asyncio.sleep(0.01)  # now queued for a slot, holding the probe
    waiting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiting

    assert breakers.get("p", "p-model").try_acquire() is not None
    assert shared.in_use() == {"p": 1}  # only the filler's


async def test_all_full_fails_at_once_without_retry_after() -> None:
    breakers, _ = registry()
    open_breaker(breakers, "primary")  # a 10 s cooldown...
    shared = bulkheads()
    await fill(shared, "backup")  # ...but the backup may free up any moment
    executor, context, _ = build(
        Scripted("primary"), Scripted("backup"), breakers=breakers, bulkheads=shared
    )

    with pytest.raises(AllProvidersUnavailableError) as raised:
        await executor.complete(REQUEST, candidates("primary", "backup"), deadline())

    assert raised.value.retry_after_s is None
    assert context.attempts == 0
    assert [r.reason for r in context.attempt_log] == ["breaker_open", "bulkhead_full"]


async def test_a_retry_with_the_bulkhead_full_moves_on() -> None:
    shared = bulkheads(size=1)

    async def sleep(seconds: float) -> None:
        await fill(shared, "primary")  # other requests take the slot during our backoff

    primary = Scripted("primary", server_error())
    executor = Executor(
        {"primary": primary, "backup": Scripted("backup")},
        RetryConfig(max_attempts=3),
        backoff=Backoff(base_s=0.1, cap_s=1, rng=random.Random(0), sleep=sleep),
        context=(context := RequestContext(request_id="r1")),
        bulkheads=shared,
    )

    result = await executor.complete(REQUEST, candidates("primary", "backup"), deadline())

    assert result.content == "backup"
    assert len(primary.calls) == 1
    assert trail(context) == [
        ("primary", "server", "retry", "server_error", None),
        ("primary", "skipped", "fallback", "bulkhead_full", None),
        ("backup", "ok", None, None, None),
    ]


async def test_a_lease_settles_only_once() -> None:
    shared = bulkheads(size=2)
    await fill(shared, "p")
    lease = executor_module._Lease()
    lease.bulkhead = shared.get("p")

    lease.settle()
    lease.settle(ignored=True)  # a second settle gives back nothing more

    assert shared.in_use() == {"p": 1}
