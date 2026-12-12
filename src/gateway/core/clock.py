"""The time source, behind a small protocol so tests can control it.

Anything that measures *elapsed* time (deadlines, backoff, breaker windows, rate limits)
takes a ``Clock`` instead of calling ``time.monotonic()`` itself. Production uses
``SYSTEM_CLOCK``; a test passes a fake whose time moves only when the test says so, so
"30 seconds later" takes no real time and can't be flaky.
"""

import time
from typing import Protocol


class Clock(Protocol):
    def monotonic(self) -> float:
        """Seconds on a clock that never goes backwards. Only differences mean anything."""
        ...


class SystemClock:
    """The real clock: ``time.monotonic()``.

    Monotonic, not ``time.time()``: wall-clock time can jump (NTP corrections, someone
    setting the clock), and a jump backwards would hand a request extra seconds, or a
    jump forwards expire it at once.
    """

    def monotonic(self) -> float:
        return time.monotonic()


SYSTEM_CLOCK: Clock = SystemClock()
