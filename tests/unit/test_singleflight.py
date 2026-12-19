"""Singleflight: one call per key however many callers, its result or error shared by all,
nothing left behind, and no caller's cancellation reaching the others."""

import asyncio

import pytest

from gateway.cache.coalesce import Singleflight


class Upstream:
    """Counts calls; each waits on ``release`` and then returns ``value`` or raises."""

    def __init__(self, value: str = "answer", error: Exception | None = None) -> None:
        self.calls = 0
        self.value = value
        self.error = error
        self.release = asyncio.Event()

    async def __call__(self) -> str:
        self.calls += 1
        await self.release.wait()
        if self.error is not None:
            raise self.error
        return self.value


async def test_concurrent_callers_share_one_call() -> None:
    flights = Singleflight[str]()
    upstream = Upstream()

    joined = [flights.join("k", upstream) for _ in range(50)]
    waiters = [asyncio.create_task(f.wait()) for f in joined]
    await asyncio.sleep(0)
    upstream.release.set()
    results = await asyncio.gather(*waiters)

    assert upstream.calls == 1
    assert results == ["answer"] * 50
    assert [f.leader for f in joined] == [True] + [False] * 49
    assert len(flights) == 0


async def test_an_error_reaches_every_caller() -> None:
    flights = Singleflight[str]()
    upstream = Upstream(error=RuntimeError("upstream down"))

    joined = [flights.join("k", upstream) for _ in range(5)]
    upstream.release.set()
    results = await asyncio.gather(*(f.wait() for f in joined), return_exceptions=True)

    assert upstream.calls == 1
    assert all(isinstance(r, RuntimeError) and str(r) == "upstream down" for r in results)
    assert len(flights) == 0


async def test_a_call_after_the_last_one_ended_starts_anew() -> None:
    flights = Singleflight[str]()
    upstream = Upstream()
    upstream.release.set()

    first = flights.join("k", upstream)
    await first.wait()
    second = flights.join("k", upstream)
    await second.wait()

    assert (first.leader, second.leader) == (True, True)
    assert upstream.calls == 2


async def test_different_keys_never_share() -> None:
    flights = Singleflight[str]()
    a, b = Upstream("a"), Upstream("b")

    fa, fb = flights.join("a", a), flights.join("b", b)
    a.release.set()
    b.release.set()

    assert (await fa.wait(), await fb.wait()) == ("a", "b")
    assert (fa.leader, fb.leader) == (True, True)


async def test_the_leader_leaving_doesnt_fail_the_followers() -> None:
    flights = Singleflight[str]()
    upstream = Upstream()
    leader = asyncio.create_task(flights.join("k", upstream).wait())
    follower = asyncio.create_task(flights.join("k", upstream).wait())
    await asyncio.sleep(0)

    leader.cancel()
    await asyncio.sleep(0)
    upstream.release.set()

    assert await follower == "answer"
    assert leader.cancelled()
    assert upstream.calls == 1


async def test_a_follower_leaving_doesnt_cancel_the_call() -> None:
    flights = Singleflight[str]()
    upstream = Upstream()
    leader = flights.join("k", upstream)
    follower = asyncio.create_task(flights.join("k", upstream).wait())
    await asyncio.sleep(0)

    follower.cancel()
    upstream.release.set()

    assert await leader.wait() == "answer"
    with pytest.raises(asyncio.CancelledError):
        await follower


async def test_an_error_nobody_waits_for_is_not_reported_as_unretrieved(
    caplog: pytest.LogCaptureFixture,
) -> None:
    flights = Singleflight[str]()
    upstream = Upstream(error=RuntimeError("boom"))
    waiter = asyncio.create_task(flights.join("k", upstream).wait())
    await asyncio.sleep(0)
    waiter.cancel()
    upstream.release.set()
    for _ in range(3):
        await asyncio.sleep(0)

    assert len(flights) == 0
    assert "never retrieved" not in caplog.text


async def test_closing_cancels_the_calls_still_running_and_waits_for_them() -> None:
    flights = Singleflight[str]()
    cleaned_up = False

    async def call() -> str:
        nonlocal cleaned_up
        try:
            await asyncio.sleep(60)
        finally:
            await asyncio.sleep(0)  # closing a connection takes a moment
            cleaned_up = True
        return "never"

    flight = flights.join("key", call)
    await asyncio.sleep(0)

    await flights.aclose()

    assert flight.task.cancelled()
    assert cleaned_up
    assert len(flights) == 0
    await flights.aclose()  # with nothing running, a no-op
