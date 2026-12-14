import pytest

from gateway.core.ttl_cache import TTLCache
from tests.fakes import FakeClock


def cache(clock: FakeClock, *, ttl_s: float = 10, max_size: int = 3) -> TTLCache[str, int]:
    return TTLCache(ttl_s=ttl_s, max_size=max_size, clock=clock)


def test_entries_live_until_their_ttl() -> None:
    clock = FakeClock()
    c = cache(clock)
    c.put("a", 1)

    clock.advance(9.999)
    assert c.get("a") == 1
    assert "a" in c

    clock.advance(0.001)
    assert c.get("a") is None
    assert "a" not in c
    assert len(c) == 0  # the expired entry was dropped when it was looked at


def test_put_again_restarts_the_ttl_and_replaces_the_value() -> None:
    clock = FakeClock()
    c = cache(clock)
    c.put("a", 1)
    clock.advance(8)
    c.put("a", 2)
    clock.advance(8)

    assert c.get("a") == 2


def test_size_is_capped_by_evicting_the_least_recently_used() -> None:
    c = cache(FakeClock(), max_size=3)
    for i, key in enumerate("abc"):
        c.put(key, i)
    c.get("a")  # a is now the most recently used; b is the least

    c.put("d", 3)

    assert len(c) == 3
    assert c.get("b") is None
    assert [c.get(k) for k in "acd"] == [0, 2, 3]


def test_a_flood_of_distinct_keys_never_grows_the_cache() -> None:
    c = cache(FakeClock(), max_size=100)
    for i in range(10_000):
        c.put(str(i), i)

    assert len(c) == 100


def test_pop_removes_and_tolerates_missing_keys() -> None:
    c = cache(FakeClock())
    c.put("a", 1)

    c.pop("a")
    c.pop("never-there")

    assert c.get("a") is None


def test_missing_key_is_none() -> None:
    assert cache(FakeClock()).get("nope") is None


@pytest.mark.parametrize(("ttl_s", "max_size"), [(0, 1), (-1, 1), (1, 0)])
def test_bounds_must_be_positive(ttl_s: float, max_size: int) -> None:
    with pytest.raises(ValueError, match="positive"):
        TTLCache(ttl_s=ttl_s, max_size=max_size)
