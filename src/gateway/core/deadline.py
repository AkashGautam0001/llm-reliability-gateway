"""Request deadlines: how long the client is willing to wait, carried through the call path.

A deadline is an *absolute* point in time, fixed once when the request arrives. Every
later step asks it how much time is left instead of starting its own fresh timer. That
is what stops a retry, or a fallback to a second provider, from still running after the
client has given up: each one gets only what remains.

Clients set it with ``X-Request-Deadline: <seconds>``, a relative budget (``20`` or
``2.5``), not a timestamp: a timestamp would only work if the client's clock agreed with
ours. Without the header the configured default applies; above the configured maximum it
is capped. See ``parse_deadline_header``.
"""

import re
from dataclasses import dataclass, field

from gateway.core.clock import SYSTEM_CLOCK, Clock
from gateway.core.errors import InvalidDeadlineError

DEADLINE_HEADER = "x-request-deadline"

# Plain decimal seconds only. float() alone would also accept "nan", "inf", "1e9",
# "-5" and "1_000": nothing a client should send, and "nan" compares false with
# everything, so it would slip past every bounds check.
_SECONDS = re.compile(r"\d{1,9}(\.\d{1,9})?")


@dataclass(frozen=True, slots=True)
class Deadline:
    """A point in time on ``clock``'s monotonic scale after which the request is too late.

    Immutable: a deadline never moves once set. Code that wants a shorter limit for one
    step (one attempt, one read) takes ``clamp(...)`` of it, which can only shrink.
    """

    expires_at: float
    budget_s: float  # the time it was given at the start, for logs
    clock: Clock = field(default=SYSTEM_CLOCK, compare=False, repr=False)

    @classmethod
    def after(cls, seconds: float, *, clock: Clock = SYSTEM_CLOCK) -> "Deadline":
        """A deadline ``seconds`` from now."""
        if seconds < 0:
            msg = f"a deadline needs a non-negative budget, got {seconds}"
            raise ValueError(msg)
        return cls(expires_at=clock.monotonic() + seconds, budget_s=seconds, clock=clock)

    def remaining(self) -> float:
        """Seconds left, never negative: an expired deadline has 0 left."""
        return max(0.0, self.expires_at - self.clock.monotonic())

    @property
    def expired(self) -> bool:
        return self.clock.monotonic() >= self.expires_at

    def fits(self, seconds: float) -> bool:
        """Whether ``seconds`` from now is still before the deadline.

        Compared on the clock's own scale (``now + seconds < expires_at``), not as
        ``seconds < remaining()``: the subtraction in ``remaining()`` rounds, and a wait
        of exactly the time left could pass that test yet end *at* the deadline.
        """
        return self.clock.monotonic() + seconds < self.expires_at

    def clamp(self, timeout_s: float) -> float:
        """``timeout_s``, or less if the deadline comes first.

        For a step with its own limit (a connect timeout, one attempt): it may not
        outlive the request.
        """
        return min(timeout_s, self.remaining())


def parse_deadline_header(value: str | None, *, default_s: float, max_s: float) -> float:
    """The budget in seconds for an ``X-Request-Deadline`` value.

    * absent → ``default_s``;
    * above ``max_s`` → ``max_s``. Capped, not refused: "I can wait 10 minutes" is a
      fine thing for a client to say, we just won't spend that long;
    * not a positive decimal number of seconds → ``InvalidDeadlineError`` (400). A
      budget of 0 would fail every request, so it's treated as a client bug.
    """
    if value is None:
        return default_s
    # No strip(): the HTTP server already removes whitespace around a header value.
    if not _SECONDS.fullmatch(value) or (seconds := float(value)) <= 0:
        raise InvalidDeadlineError(
            f"X-Request-Deadline must be a positive number of seconds, such as 30 or 2.5; "
            f"got {value[:32]!r}."
        )
    return min(seconds, max_s)
