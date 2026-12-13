"""The bulkhead on its own: slots, the bounded wait, and the per-provider registry."""

import asyncio

import pytest

from gateway.resilience.bulkhead import Bulkhead, Bulkheads
from gateway.routing.config import BulkheadConfig


async def test_slots_up_to_the_limit_are_granted_at_once() -> None:
    bulkhead = Bulkhead(2, max_wait_s=0)

    assert await bulkhead.try_acquire() is True
    assert await bulkhead.try_acquire() is True
    assert bulkhead.in_use == 2


async def test_a_full_bulkhead_with_no_wait_refuses_at_once() -> None:
    bulkhead = Bulkhead(1, max_wait_s=0)
    await bulkhead.try_acquire()

    assert await bulkhead.try_acquire() is False
    assert bulkhead.in_use == 1


async def test_a_full_bulkhead_refuses_after_the_wait() -> None:
    bulkhead = Bulkhead(1, max_wait_s=0.02)
    await bulkhead.try_acquire()
    loop = asyncio.get_running_loop()

    start = loop.time()
    assert await bulkhead.try_acquire() is False
    assert loop.time() - start >= 0.015
    bulkhead.release()
    assert await bulkhead.try_acquire() is True  # the timed-out waiter left no trace


async def test_a_slot_freed_during_the_wait_is_taken() -> None:
    bulkhead = Bulkhead(1, max_wait_s=5)
    await bulkhead.try_acquire()

    waiter = asyncio.create_task(bulkhead.try_acquire())
    await asyncio.sleep(0)
    bulkhead.release()

    assert await waiter is True
    assert bulkhead.in_use == 1


async def test_the_caller_can_only_shorten_the_wait() -> None:
    bulkhead = Bulkhead(1, max_wait_s=0)
    await bulkhead.try_acquire()

    # A longer wait than configured is not granted: 0 still means "don't queue".
    assert await bulkhead.try_acquire(max_wait_s=10) is False


async def test_a_deadline_already_past_means_no_wait() -> None:
    bulkhead = Bulkhead(1, max_wait_s=5)
    await bulkhead.try_acquire()

    assert await bulkhead.try_acquire(max_wait_s=-1) is False


async def test_a_free_slot_is_granted_even_with_no_time_to_wait() -> None:
    bulkhead = Bulkhead(1, max_wait_s=5)

    assert await bulkhead.try_acquire(max_wait_s=0) is True


async def test_release_without_acquire_is_a_bug() -> None:
    bulkhead = Bulkhead(1, max_wait_s=0)

    with pytest.raises(RuntimeError, match="released more often"):
        bulkhead.release()


@pytest.mark.parametrize(("limit", "max_wait_s"), [(0, 0.1), (1, -0.1)])
def test_nonsense_settings_are_rejected(limit: int, max_wait_s: float) -> None:
    with pytest.raises(ValueError, match="invalid bulkhead"):
        Bulkhead(limit, max_wait_s=max_wait_s)


def test_the_registry_sizes_each_provider() -> None:
    bulkheads = Bulkheads(BulkheadConfig(max_concurrent=8, max_wait_s=0, providers={"slow": 2}))

    assert bulkheads.get("slow") is bulkheads.get("slow")
    assert bulkheads.get("slow").limit == 2
    assert bulkheads.get("other").limit == 8  # the default


async def test_the_registry_reports_slots_in_use() -> None:
    bulkheads = Bulkheads(BulkheadConfig(max_concurrent=4, max_wait_s=0))
    await bulkheads.get("a").try_acquire()
    bulkheads.get("b")

    assert bulkheads.in_use() == {"a": 1, "b": 0}
