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
* no time left means no further attempt (``classify`` fails it).

When the candidates or attempts run out, the last error is raised as it is: its status
(502, 504, 503 upstream rate-limited) says more than a generic "nothing worked".

Streaming: fallback is only possible **before the first chunk**. Until then a stream is
just an attempt that may fail; once a chunk has been handed on, the client has part of
an answer, and a failure is reported in the stream instead (see ``sse_body``).

Built by composition, not inheritance: the executor *has* providers, a backoff, a clock
and a request context, all passed in, so tests swap any of them.
"""

from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass

from gateway.core.clock import SYSTEM_CLOCK, Clock
from gateway.core.context import AttemptRecord, RequestContext
from gateway.core.deadline import Deadline
from gateway.core.logging import get_logger
from gateway.domain import ChatChunk, ChatRequest, ChatResult, ProviderError
from gateway.providers import Provider
from gateway.resilience.backoff import Backoff
from gateway.resilience.retry import RetryAction, RetryDecision, classify
from gateway.resilience.timeouts import complete_within, stream_within
from gateway.routing.config import Candidate, RetryConfig

log = get_logger("gateway.executor")

# An opened stream: its first chunk (None if it ended at once) and the rest.
_OpenStream = tuple[ChatChunk | None, AsyncGenerator[ChatChunk, None]]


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
    ) -> None:
        self._providers = providers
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

        return await self._run(candidates, deadline, attempt)

    async def stream(
        self, request: ChatRequest, candidates: Sequence[Candidate], deadline: Deadline
    ) -> AsyncIterator[ChatChunk]:
        """The chunks of the first candidate whose stream gets as far as a first chunk.

        One generator for the whole loop, so a caller waiting for the first chunk waits
        across every retry, backoff and fallback, and can cancel all of it at once (a
        client that leaves). After the first chunk, errors pass through unchanged.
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
                return await anext(chunks), chunks
            except StopAsyncIteration:
                return None, chunks
            except BaseException:
                # This attempt failed (or we're cancelled): close it before moving on.
                await chunks.aclose()
                raise

        first, chunks = await self._run(candidates, deadline, attempt)
        try:
            if first is None:
                return
            yield first
            async for chunk in chunks:
                yield chunk
        finally:
            await chunks.aclose()

    async def _run[T](
        self,
        candidates: Sequence[Candidate],
        deadline: Deadline,
        attempt: Callable[[Candidate], Awaitable[T]],
    ) -> T:
        if not candidates:
            msg = "the executor needs at least one candidate"
            raise ValueError(msg)
        attempts_left = self._retry.max_attempts
        for index, candidate in enumerate(candidates):
            untried = len(candidates) - index - 1  # fallbacks after this candidate
            retries = 0
            while True:
                # No "is there time?" check here: classify() already fails a request with
                # no time left, and an attempt started at the deadline fails at once.
                attempts_left -= 1
                self._begin(candidate)
                start = self._clock.monotonic()
                try:
                    result = await attempt(candidate)
                except ProviderError as error:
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
                    )
                    self._end(candidate, start, error=error, decision=decision, step=step)
                    if step.action is RetryAction.RETRY:
                        await self._backoff.sleep(step.backoff_s)
                        retries += 1
                        continue
                    if step.action is RetryAction.FALLBACK:
                        break
                    raise
                self._end(candidate, start)
                self.served_by = candidate
                return result
        # Unreachable: the last candidate's failure is always a FAIL step, which raises.
        raise AssertionError("unreachable")  # pragma: no cover

    def _next_step(
        self,
        decision: RetryDecision,
        *,
        retries: int,
        attempts_left: int,
        untried: int,
        deadline: Deadline,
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
                if deadline.fits(backoff_s):
                    return _Step(RetryAction.RETRY, backoff_s=backoff_s)
                limit = "deadline"  # the wait would leave no time for the retry
        if untried == 0:
            return _Step(RetryAction.FAIL, limit=limit or "candidates")
        if attempts_left == 0:
            return _Step(RetryAction.FAIL, limit="attempts")
        return _Step(RetryAction.FALLBACK, limit=limit)

    def _begin(self, candidate: Candidate) -> None:
        if self._context is not None:
            self._context.record_attempt(candidate.provider, candidate.model)

    def _end(
        self,
        candidate: Candidate,
        start: float,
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
            )
        )


@dataclass(frozen=True, slots=True)
class _Step:
    """What the executor does after a failed attempt."""

    action: RetryAction
    # Set when a limit overrode the classification: "attempts", "deadline" (a retry's
    # wait wouldn't fit) or "candidates" (a fallback with none left).
    limit: str | None = None
    backoff_s: float = 0.0  # RETRY only: how long to wait first
