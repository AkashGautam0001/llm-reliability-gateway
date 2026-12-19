"""The attempt loop: one request, its ordered candidates, one deadline.

For each attempt the executor calls a candidate under its timeouts. On a failure it
asks ``classify`` what to do, and then:

* **RETRY**: waits with ``Backoff`` and calls the same candidate again;
* **FALLBACK**: moves on to the next candidate;
* **FAIL**: stops, and the error goes to the client.

Limits on top of the classification:

* at most ``retry.max_attempts`` attempts per request, all candidates together;
* a retry never takes an attempt that an untried fallback still needs. With 3 attempts
  and 2 candidates the primary gets one retry, not two, so the fallback still runs;
* a retry whose backoff wouldn't fit the deadline becomes a fallback;
* a retry the provider's retry budget can't pay for becomes a fallback (optional, from
  ``RetryBudgets``: every first attempt at a provider deposits, every retry spends);
* no time left means no further attempt (``classify`` fails it).

When the candidates or attempts run out, the last error is raised as it is: its status
(502, 504, 503 upstream rate-limited) says more than a generic "nothing worked".

Circuit breakers (optional, one per provider+model from a ``BreakerRegistry``): before
each attempt the candidate's breaker is asked for a permit. A refused candidate is
*skipped*: no call, no attempt used, a "skipped" entry in the attempt log, and on to the
next candidate. Every call's outcome is reported back, so the breakers learn from real
traffic. If every candidate is skipped, the request fails at once with 503
``all_providers_unavailable``, with a Retry-After of the soonest cooldown end.

Bulkheads (optional, one per provider from ``Bulkheads``): after the breaker, each call
takes a slot in its provider's bulkhead, waiting at most ``max_wait_s`` (never past the
deadline). A full bulkhead is skipped like an open breaker: the provider is busy, so the
next candidate gets the request. The slot is held until the call ends; for a stream,
until the stream ends. A breaker permit and a bulkhead slot together are a call's
*lease*, given back exactly once whichever way the call ends.

Streaming: fallback is only possible **before the first chunk**. Until then a stream is
just an attempt that may fail; once a chunk has been handed on, the client has part of
an answer, and a failure is reported in the stream instead (see ``sse_body``).

Built by composition, not inheritance: the executor *has* providers, a backoff, a clock
and a request context, all passed in, so tests swap any of them.
"""

from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial

from opentelemetry import trace
from opentelemetry.semconv._incubating.attributes import gen_ai_attributes as gen_ai
from opentelemetry.trace import NoOpTracer, Span, SpanKind, StatusCode, Tracer

from gateway.core.clock import SYSTEM_CLOCK, Clock
from gateway.core.context import AttemptRecord, RequestContext
from gateway.core.deadline import Deadline
from gateway.core.errors import AllProvidersUnavailableError
from gateway.core.logging import get_logger
from gateway.domain import ChatChunk, ChatRequest, ChatResult, ProviderError, Usage
from gateway.providers import Provider
from gateway.resilience.backoff import Backoff
from gateway.resilience.breaker import BreakerRegistry, BreakerState, CircuitBreaker, Permit
from gateway.resilience.bulkhead import Bulkhead, Bulkheads
from gateway.resilience.retry import RetryAction, RetryDecision, classify
from gateway.resilience.retry_budget import RetryBudget, RetryBudgets
from gateway.resilience.timeouts import complete_within, stream_within
from gateway.routing.config import Candidate, RetryConfig
from gateway.telemetry.metrics import GatewayMetrics

log = get_logger("gateway.executor")

# An opened stream: who serves it, its first chunk (None if it ended at once), the rest.
_OpenStream = tuple[Candidate, ChatChunk | None, AsyncGenerator[ChatChunk, None]]


class Executor:
    """Runs one request's attempts. Cheap to build: one per request."""

    def __init__(
        self,
        providers: Mapping[str, Provider],
        retry: RetryConfig,
        *,
        backoff: Backoff | None = None,
        clock: Clock = SYSTEM_CLOCK,
        context: RequestContext | None = None,
        breakers: BreakerRegistry | None = None,
        budgets: RetryBudgets | None = None,
        bulkheads: Bulkheads | None = None,
        metrics: GatewayMetrics | None = None,
        tracer: Tracer | None = None,
    ) -> None:
        self._providers = providers
        self._breakers = breakers
        self._budgets = budgets
        self._bulkheads = bulkheads
        self._metrics = metrics
        self._tracer = tracer or NoOpTracer()
        self._retry = retry
        self._backoff = backoff or Backoff(base_s=retry.base_s, cap_s=retry.cap_s)
        self._clock = clock
        self._context = context
        # The candidate whose answer the client gets; set when an attempt succeeds.
        self.served_by: Candidate | None = None

    async def complete(
        self, request: ChatRequest, candidates: Sequence[Candidate], deadline: Deadline
    ) -> ChatResult:
        """A non-streamed answer from the first candidate that gives one."""

        def attempt(candidate: Candidate) -> Awaitable[ChatResult]:
            return complete_within(
                self._providers[candidate.provider],
                request,
                model=candidate.model,
                timeouts=candidate.timeouts,
                deadline=deadline,
            )

        result, lease = await self._run(request.model, candidates, deadline, attempt)
        _record_usage(lease.span, result.usage)
        lease.settle()
        return result

    async def stream(
        self, request: ChatRequest, candidates: Sequence[Candidate], deadline: Deadline
    ) -> AsyncIterator[ChatChunk]:
        """The chunks of the first candidate whose stream gets as far as a first chunk.

        One generator for the whole loop, so a caller waiting for the first chunk waits
        across every retry, backoff and fallback, and can cancel all of it at once (a
        client that leaves).

        The breaker hears how the whole stream went, not just its start: a provider that
        keeps cutting streams halfway is failing. A client that leaves early says nothing
        about the provider, so that outcome is ignored (and a probe slot freed).

        After the first chunk the stream is *committed*: the client has part of one
        provider's answer, and another provider's answer can't be spliced onto it. A
        failure from then on is never retried or sent elsewhere. It is recorded as a
        stream cut (``upstream_stream_cut`` in the logs, the attempt marked as failed)
        and raised to the caller, which reports it in-stream (see ``sse_body``).
        """

        async def attempt(candidate: Candidate) -> _OpenStream:
            chunks = stream_within(
                self._providers[candidate.provider],
                request,
                model=candidate.model,
                timeouts=candidate.timeouts,
                deadline=deadline,
            )
            try:
                return candidate, await anext(chunks), chunks
            except StopAsyncIteration:
                return candidate, None, chunks
            except BaseException:
                # This attempt failed (or we're cancelled): close it before moving on.
                await chunks.aclose()
                raise

        (served_by, first, chunks), lease = await self._run(
            request.model, candidates, deadline, attempt
        )
        received = 0  # chunks handed on; > 0 means committed
        finished = False
        cut: ProviderError | None = None
        try:
            if first is not None:
                received += 1
                lease.span.add_event("first_chunk")
                _record_usage(lease.span, first.usage)
                yield first
                async for chunk in chunks:
                    received += 1
                    _record_usage(lease.span, chunk.usage)
                    yield chunk
            finished = True
        except ProviderError as error:
            cut = error
            self._stream_cut(served_by, error, received=received, deadline=deadline)
            raise
        finally:
            await chunks.aclose()
            lease.settle(cut, ignored=not finished and cut is None)

    def _stream_cut(
        self, candidate: Candidate, error: ProviderError, *, received: int, deadline: Deadline
    ) -> None:
        """Record a failure after the stream was committed. The policy decides as for any
        failure, and for a committed stream it always says: fail, "after_first_token"."""
        decision = classify(
            error,
            time_left_s=deadline.remaining(),
            max_retry_after_s=self._retry.cap_s,
            committed=True,
        )
        log.warning(
            "upstream_stream_cut",
            provider=candidate.provider,
            model=candidate.model,
            category=error.category.value,
            upstream_status=error.status,
            upstream_request_id=error.upstream_request_id,
            detail=error.message,
            chunks_received=received,
            action=decision.action.value,
            reason=decision.reason,
        )
        if self._context is not None and self._context.attempt_log:
            # The attempt was logged "ok" when its first chunk arrived; it didn't end ok.
            self._context.attempt_log[-1] = replace(
                self._context.attempt_log[-1],
                outcome=error.category.value,
                action=decision.action.value,
                reason=decision.reason,
            )

    async def _run[T](
        self,
        alias: str,
        candidates: Sequence[Candidate],
        deadline: Deadline,
        attempt: Callable[[Candidate], Awaitable[T]],
    ) -> tuple[T, "_Lease"]:
        """The first successful attempt's result, and its lease for the caller to settle:
        a result can still turn out bad (a stream cut later), and a stream keeps its
        bulkhead slot until it ends."""
        if not candidates:
            msg = "the executor needs at least one candidate"
            raise ValueError(msg)
        attempts_left = self._retry.max_attempts
        last_error: ProviderError | None = None
        skipped: list[CircuitBreaker] = []  # breakers that refused a candidate
        busy = False  # a candidate was skipped for a full bulkhead
        for index, candidate in enumerate(candidates):
            untried = len(candidates) - index - 1  # fallbacks after this candidate
            breaker = self._breaker_for(candidate)
            budget = None if self._budgets is None else self._budgets.get(candidate.provider)
            bulkhead = None if self._bulkheads is None else self._bulkheads.get(candidate.provider)
            retries = 0
            retry_reason: str | None = None  # set when the next attempt is a retry
            while True:
                # Asked before every attempt, retries too: our own failures may have just
                # opened the breaker, and other requests may have filled the bulkhead.
                state = None if breaker is None else breaker.state
                lease = await self._lease(breaker, state, bulkhead, deadline)
                if isinstance(lease, str):  # refused: the reason it's skipped
                    self._skip(candidate, lease, state, untried=untried)
                    busy = busy or lease == _BULKHEAD_FULL
                    if breaker is not None and lease != _BULKHEAD_FULL:
                        skipped.append(breaker)
                    break
                # No "is there time?" check here: classify() already fails a request with
                # no time left, and an attempt started at the deadline fails at once.
                attempts_left -= 1
                if budget is not None and retries == 0:
                    budget.deposit()  # a first attempt earns retries; a retry doesn't
                self._begin(candidate)
                lease.span = self._start_span(
                    candidate,
                    number=self._retry.max_attempts - attempts_left,
                    retry_reason=retry_reason,
                    state=state,
                )
                lease.on_end = partial(self._call_ended, candidate, lease.span)
                if self._metrics is not None:
                    if retry_reason is not None:
                        self._metrics.retry(candidate.provider, retry_reason)
                    elif index > 0:
                        previous = candidates[index - 1]
                        self._metrics.fallback(alias, previous.provider, candidate.provider)
                start = self._clock.monotonic()
                try:
                    # Current only while we wait here, so the HTTP request's span becomes
                    # its child; it ends with the lease (a stream's, with the stream).
                    with trace.use_span(
                        lease.span, record_exception=False, set_status_on_exception=False
                    ):
                        result = await attempt(candidate)
                except ProviderError as error:
                    lease.settle(error)
                    last_error = error
                    decision = classify(
                        error,
                        time_left_s=deadline.remaining(),
                        max_retry_after_s=self._retry.cap_s,
                    )
                    step = self._next_step(
                        decision,
                        retries=retries,
                        attempts_left=attempts_left,
                        untried=untried,
                        deadline=deadline,
                        budget=budget,
                    )
                    self._end(candidate, start, state, error=error, decision=decision, step=step)
                    if step.action is RetryAction.RETRY:
                        await self._backoff.sleep(step.backoff_s)
                        retries += 1
                        retry_reason = decision.reason
                        continue
                    if step.action is RetryAction.FALLBACK:
                        break
                    raise
                except BaseException:
                    # Cancelled (the client left): no verdict, but free the permit and the
                    # slot, or a half-open breaker would wait forever for this probe.
                    lease.settle(ignored=True)
                    raise
                self._end(candidate, start, state)
                self.served_by = candidate
                return result, lease
        # Only skips get here: a failure on the last candidate tried is a FAIL step, which
        # raises. After a real failure, that error says more than "unavailable".
        if last_error is not None:
            raise last_error
        # A full bulkhead can free up any moment: no wait worth advising then.
        waits = [wait for breaker in skipped if (wait := breaker.cooldown_left_s()) > 0]
        retry_after_s = min(waits) if waits and not busy else None
        raise AllProvidersUnavailableError(retry_after_s=retry_after_s)

    async def _lease(
        self,
        breaker: CircuitBreaker | None,
        state: BreakerState | None,
        bulkhead: Bulkhead | None,
        deadline: Deadline,
    ) -> "_Lease | str":
        """Permission for one call: a lease, or the reason the candidate is skipped.

        The breaker first: it answers at once, and an open one saves waiting for a slot.
        """
        lease = _Lease()
        if breaker is not None and state is not None:
            permit = breaker.try_acquire()
            if permit is None:
                return f"breaker_{state.value}"
            lease.permit = (breaker, permit)
        if bulkhead is not None:
            try:
                acquired = await bulkhead.try_acquire(max_wait_s=deadline.remaining())
            except BaseException:
                lease.settle(ignored=True)  # cancelled while waiting: give the permit back
                raise
            if not acquired:
                lease.settle(ignored=True)  # no call made: nothing for the breaker to learn
                return _BULKHEAD_FULL
            lease.bulkhead = bulkhead
        return lease

    def _breaker_for(self, candidate: Candidate) -> CircuitBreaker | None:
        if self._breakers is None:
            return None
        return self._breakers.get(candidate.provider, candidate.model)

    def _skip(
        self, candidate: Candidate, reason: str, state: BreakerState | None, *, untried: int
    ) -> None:
        action = RetryAction.FALLBACK if untried else RetryAction.FAIL
        log.info(
            "attempt_skipped",
            provider=candidate.provider,
            model=candidate.model,
            reason=reason,
            breaker=None if state is None else state.value,
            action=action.value,
        )
        # No call, so no span: an event on the request's, or an open breaker's fallback
        # would look like the first choice. (Over already if a shared call outlived it.)
        span = trace.get_current_span()
        if span.is_recording():
            span.add_event(
                "candidate_skipped",
                {
                    gen_ai.GEN_AI_PROVIDER_NAME: candidate.provider,
                    gen_ai.GEN_AI_REQUEST_MODEL: candidate.model,
                    "gateway.skip.reason": reason,
                },
            )
        if self._context is None:
            return
        self._context.record_skip(candidate.provider, candidate.model)
        self._context.attempt_log.append(
            AttemptRecord(
                provider=candidate.provider,
                model=candidate.model,
                outcome="skipped",
                duration_ms=0.0,
                action=action.value,
                reason=reason,
                breaker=None if state is None else state.value,
            )
        )

    def _next_step(
        self,
        decision: RetryDecision,
        *,
        retries: int,
        attempts_left: int,
        untried: int,
        deadline: Deadline,
        budget: RetryBudget | None = None,
    ) -> "_Step":
        """What actually happens next: the classification, within the limits."""
        if decision.action is RetryAction.FAIL:
            return _Step(RetryAction.FAIL)
        limit: str | None = None
        if decision.action is RetryAction.RETRY:
            if attempts_left <= untried:
                # Retrying would take an attempt that a fallback still needs (or none
                # are left at all).
                limit = "attempts"
            else:
                backoff_s = self._backoff.delay(retries, retry_after_s=decision.retry_after_s)
                if not deadline.fits(backoff_s):
                    limit = "deadline"  # the wait would leave no time for the retry
                # Asked last, so a token is spent only on a retry that will happen.
                elif budget is None or budget.try_spend():
                    return _Step(RetryAction.RETRY, backoff_s=backoff_s)
                else:
                    limit = "budget"  # too many retries to this provider lately
        if untried == 0:
            return _Step(RetryAction.FAIL, limit=limit or "candidates")
        if attempts_left == 0:
            return _Step(RetryAction.FAIL, limit="attempts")
        return _Step(RetryAction.FALLBACK, limit=limit)

    def _start_span(
        self,
        candidate: Candidate,
        *,
        number: int,
        retry_reason: str | None,
        state: BreakerState | None,
    ) -> Span:
        attributes: dict[str, str | int] = {
            gen_ai.GEN_AI_OPERATION_NAME: "chat",
            gen_ai.GEN_AI_PROVIDER_NAME: candidate.provider,
            gen_ai.GEN_AI_REQUEST_MODEL: candidate.model,
            "gateway.attempt.number": number,
        }
        if retry_reason is not None:
            attributes["gateway.attempt.retry_reason"] = retry_reason
        if state is not None:
            attributes["gateway.breaker.state"] = state.value
        return self._tracer.start_span(
            f"chat {candidate.model}", kind=SpanKind.CLIENT, attributes=attributes
        )

    def _call_ended(
        self, candidate: Candidate, span: Span, outcome: str, error: ProviderError | None
    ) -> None:
        """A call is over, however it went: count it and end its span."""
        if self._metrics is not None:
            self._metrics.attempt(candidate.provider, outcome)
        span.set_attribute("gateway.attempt.outcome", outcome)
        if error is not None:
            # The category only: a provider's message can quote the request. It is logged.
            span.set_status(StatusCode.ERROR, outcome)
            span.set_attribute("error.type", outcome)
            if error.timeout is not None:
                span.set_attribute("gateway.timeout", error.timeout)
        span.end()

    def _begin(self, candidate: Candidate) -> None:
        if self._context is not None:
            self._context.record_attempt(candidate.provider, candidate.model)

    def _end(
        self,
        candidate: Candidate,
        start: float,
        state: BreakerState | None,
        *,
        error: ProviderError | None = None,
        decision: RetryDecision | None = None,
        step: "_Step | None" = None,
    ) -> None:
        duration_ms = round((self._clock.monotonic() - start) * 1000, 2)
        if error is not None and decision is not None and step is not None:
            log.warning(
                "attempt_failed",
                provider=candidate.provider,
                model=candidate.model,
                category=error.category.value,
                upstream_status=error.status,
                upstream_request_id=error.upstream_request_id,
                detail=error.message,
                action=step.action.value,
                reason=decision.reason,
                limit=step.limit,
                backoff_ms=round(step.backoff_s * 1000, 2),
                duration_ms=duration_ms,
                breaker=None if state is None else state.value,
            )
        if self._context is None:
            return
        self._context.attempt_log.append(
            AttemptRecord(
                provider=candidate.provider,
                model=candidate.model,
                outcome="ok" if error is None else error.category.value,
                duration_ms=duration_ms,
                action=None if step is None else step.action.value,
                reason=None if decision is None else decision.reason,
                limit=None if step is None else step.limit,
                breaker=None if state is None else state.value,
            )
        )


_BULKHEAD_FULL = "bulkhead_full"


def _record_usage(span: Span, usage: Usage | None) -> None:
    if usage is not None:
        span.set_attribute(gen_ai.GEN_AI_USAGE_INPUT_TOKENS, usage.input_tokens)
        span.set_attribute(gen_ai.GEN_AI_USAGE_OUTPUT_TOKENS, usage.output_tokens)


class _Lease:
    """What one call holds while it runs: a breaker permit and a bulkhead slot, each
    optional. Settled exactly once, by whoever learns how the call ended."""

    __slots__ = ("_settled", "bulkhead", "on_end", "permit", "span")

    def __init__(self) -> None:
        self.permit: tuple[CircuitBreaker, Permit] | None = None
        self.bulkhead: Bulkhead | None = None
        # The call's trace span, and who is told how it ended (the outcome, and the error
        # if there was one); none until a call is made.
        self.span: Span = trace.INVALID_SPAN
        self.on_end: Callable[[str, ProviderError | None], None] | None = None
        self._settled = False

    def settle(self, error: ProviderError | None = None, *, ignored: bool = False) -> None:
        """Give the slot back and tell the breaker: success, ``error``, or nothing."""
        if self._settled:
            return
        self._settled = True
        if self.bulkhead is not None:
            self.bulkhead.release()
        if self.permit is not None:
            breaker, permit = self.permit
            if ignored:
                breaker.record_ignored(permit)
            else:
                breaker.record(permit, error)
        if self.on_end is not None:
            if ignored:
                self.on_end("aborted", None)
            else:
                self.on_end("ok" if error is None else error.category.value, error)


@dataclass(frozen=True, slots=True)
class _Step:
    """What the executor does after a failed attempt."""

    action: RetryAction
    # Set when a limit overrode the classification: "attempts", "deadline" (a retry's
    # wait wouldn't fit), "budget" (the provider's retry budget is spent) or "candidates"
    # (a fallback with none left).
    limit: str | None = None
    backoff_s: float = 0.0  # RETRY only: how long to wait first
