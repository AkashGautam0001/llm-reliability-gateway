"""How long to wait before retrying: exponential backoff with full jitter.

    delay(attempt) = uniform(0, min(cap_s, base_s * 2**attempt))

*Exponential* so that a provider in trouble gets more room with every retry. *Capped*
so one request never sleeps for minutes. And *full jitter*, a random point anywhere in
that window rather than the window's end: when a provider blips, every request that
failed in that instant would otherwise retry in the same instant, and the synchronised
wave knocks it over again (a thundering herd). Spread uniformly, the retries arrive as
a trickle. Full jitter does that best for the least total waiting (AWS Architecture
Blog, "Exponential Backoff and Jitter").

Two more rules:

* a provider's ``Retry-After`` is a floor: never retry sooner than it asked;
* the wait must leave time for the retry itself: if it would reach the request
  deadline, don't sleep at all, and let the caller fall back or give up instead.

The random source and the sleep function are injected, so tests are deterministic and
take no real time.
"""

import asyncio
import random
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from gateway.core.deadline import Deadline

Sleeper = Callable[[float], Awaitable[None]]

# 2**64 times any sensible base is far past any cap; stopping the exponent here keeps the
# arithmetic finite (2.0**1100 overflows a float) for an attempt count of any size.
_MAX_EXPONENT = 64


@dataclass(frozen=True, slots=True)
class Backoff:
    base_s: float
    cap_s: float
    # Not for security: when to retry is not a secret, so the fast generator is right.
    rng: random.Random = field(default_factory=random.Random, compare=False, repr=False)
    sleep: Sleeper = field(default=asyncio.sleep, compare=False, repr=False)

    def __post_init__(self) -> None:
        if not 0 < self.base_s <= self.cap_s:
            msg = f"need 0 < base_s <= cap_s, got base_s={self.base_s}, cap_s={self.cap_s}"
            raise ValueError(msg)

    def ceiling(self, attempt: int) -> float:
        """The top of the jitter window before retry number ``attempt`` (0 = first retry)."""
        if attempt < 0:
            msg = f"attempt must be >= 0, got {attempt}"
            raise ValueError(msg)
        return min(self.cap_s, self.base_s * 2.0 ** min(attempt, _MAX_EXPONENT))

    def delay(self, attempt: int, *, retry_after_s: float | None = None) -> float:
        """A random delay in ``[0, ceiling(attempt)]``, raised to ``retry_after_s`` if the
        provider asked for longer."""
        jittered = self.rng.uniform(0, self.ceiling(attempt))
        return max(jittered, retry_after_s or 0.0)

    async def wait(
        self, attempt: int, *, deadline: Deadline, retry_after_s: float | None = None
    ) -> bool:
        """Sleep before retry number ``attempt``; ``False``, without sleeping, if the wait
        would leave no time for the retry before ``deadline``."""
        delay = self.delay(attempt, retry_after_s=retry_after_s)
        if not deadline.fits(delay):
            return False
        await self.sleep(delay)
        return True
