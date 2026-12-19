"""The admission limiter on its own: slots, the bounded queue, and the bounded wait."""

import asyncio

import pytest

from gateway.resilience.admission import AdmissionLimiter


async def test_requests_up_to_the_limit_are_admitted_at_once() -> None:
    limiter = AdmissionLimiter(2, max_queue=0, max_wait_s=0)

    assert await limiter.try_acquire() is True
    assert await limiter.try_acquire() is True
    assert (limiter.in_flight, limiter.queued) == (2, 0)


async def test_without_a_queue_the_excess_is_refused_at_once() -> None:
    limiter = AdmissionLimiter(1, max_queue=0, max_wait_s=5)
    await limiter.try_acquire()

    assert await limiter.try_acquire() is False
    assert limiter.in_flight == 1


async def test_without_a_wait_the_excess_is_refused_at_once() -> None:
    limiter = AdmissionLimiter(1, max_queue=10, max_wait_s=0)
    await limiter.try_acquire()

    assert await limiter.try_acquire() is False
    assert limiter.queued == 0


async def test_a_queued_request_is_admitted_when_a_slot_frees() -> None:
    limiter = AdmissionLimiter(1, max_queue=1, max_wait_s=5)
    await limiter.try_acquire()

    waiting = asyncio.create_task(limiter.try_acquire())
    await asyncio.sleep(0)
    assert limiter.queued == 1
    limiter.release()

    assert await waiting is True
    assert (limiter.in_flight, limiter.queued) == (1, 0)


async def test_a_queued_request_gives_up_after_the_wait() -> None:
    limiter = AdmissionLimiter(1, max_queue=1, max_wait_s=0.02)
    await limiter.try_acquire()

    assert await limiter.try_acquire() is False
    assert (limiter.in_flight, limiter.queued) == (1, 0)
    limiter.release()
    assert await limiter.try_acquire() is True  # the timed-out waiter left no trace


async def test_a_full_queue_refuses_at_once() -> None:
    limiter = AdmissionLimiter(1, max_queue=1, max_wait_s=5)
    await limiter.try_acquire()
    queued = asyncio.create_task(limiter.try_acquire())
    await asyncio.sleep(0)

    loop = asyncio.get_running_loop()
    start = loop.time()
    assert await limiter.try_acquire() is False
    assert loop.time() - start < 0.05  # not after the 5 s wait

    queued.cancel()
    with pytest.raises(asyncio.CancelledError):
        await queued
    assert limiter.queued == 0  # a cancelled waiter leaves the queue too


async def test_release_without_acquire_is_a_bug() -> None:
    limiter = AdmissionLimiter(1, max_queue=0, max_wait_s=0)

    with pytest.raises(RuntimeError, match="released more often"):
        limiter.release()


@pytest.mark.parametrize(
    ("max_in_flight", "max_queue", "max_wait_s"), [(0, 0, 0.0), (1, -1, 0.0), (1, 0, -0.1)]
)
def test_nonsense_settings_are_rejected(
    max_in_flight: int, max_queue: int, max_wait_s: float
) -> None:
    with pytest.raises(ValueError, match="invalid admission limits"):
        AdmissionLimiter(max_in_flight, max_queue=max_queue, max_wait_s=max_wait_s)


async def test_wait_idle_returns_once_the_last_request_is_done() -> None:
    limiter = AdmissionLimiter(2, max_queue=0, max_wait_s=0)
    assert await limiter.wait_idle(0.01)  # nothing has started
    await limiter.try_acquire()
    await limiter.try_acquire()
    waiting = asyncio.create_task(limiter.wait_idle(5))

    limiter.release()
    await asyncio.sleep(0)
    assert not waiting.done()
    limiter.release()

    assert await waiting


async def test_wait_idle_gives_up_after_its_timeout() -> None:
    limiter = AdmissionLimiter(1, max_queue=0, max_wait_s=0)
    await limiter.try_acquire()

    assert not await limiter.wait_idle(0.01)
