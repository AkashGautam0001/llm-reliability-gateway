"""Test doubles shared across test modules (importable as ``tests.fakes``)."""

import asyncio
import socket
import uuid
from collections.abc import AsyncIterator
from datetime import datetime

from pydantic import SecretStr
from redis.exceptions import ConnectionError as RedisConnectionError

from gateway.auth.keys import generate_api_key, hash_api_key
from gateway.auth.principal import ALL_ALIASES
from gateway.auth.store import StoredKey
from gateway.cache.store import CachedCompletion
from gateway.core.budgets import Budget
from gateway.domain import (
    ChatChunk,
    ChatRequest,
    ChatResult,
    FinishReason,
    ProviderError,
    Usage,
)
from gateway.providers import CallTimeouts
from gateway.settings import Environment

DEFAULT_CHUNKS: tuple[ChatChunk | ProviderError, ...] = (
    ChatChunk(content="Hello"),
    ChatChunk(content=" from the fake."),
    ChatChunk(finish_reason=FinishReason.STOP),
    ChatChunk(usage=Usage(5, 4)),
)


class FakeProvider:
    """Records each call; returns ``result`` or raises ``error``.

    ``stream()`` yields ``chunks`` in order; a ``ProviderError`` among them is raised at
    that point (before the first chunk, or mid-stream). ``closed`` counts streams that
    were closed, whether they finished or were abandoned.
    """

    def __init__(
        self,
        result: ChatResult | None = None,
        error: ProviderError | None = None,
        *,
        name: str = "fake",
        delay_s: float = 0,
    ) -> None:
        self.result = result or ChatResult(
            model="mock-small-v1",
            content="Hello from the fake.",
            finish_reason=FinishReason.STOP,
            usage=Usage(5, 4),
        )
        self.error = error
        self.chunks: tuple[ChatChunk | ProviderError, ...] = DEFAULT_CHUNKS
        self.closed = 0
        self.delay_s = delay_s
        self._name = name
        self.calls: list[tuple[ChatRequest, str]] = []
        self.timeouts: list[CallTimeouts | None] = []  # per call, as the gateway passed them

    @property
    def name(self) -> str:
        return self._name

    async def complete(
        self, request: ChatRequest, *, model: str, timeouts: CallTimeouts | None = None
    ) -> ChatResult:
        self.calls.append((request, model))
        self.timeouts.append(timeouts)
        if self.delay_s:
            await asyncio.sleep(self.delay_s)
        if self.error is not None:
            raise self.error
        return self.result

    async def stream(
        self, request: ChatRequest, *, model: str, timeouts: CallTimeouts | None = None
    ) -> AsyncIterator[ChatChunk]:
        self.calls.append((request, model))
        self.timeouts.append(timeouts)
        try:
            for item in self.chunks:
                if self.delay_s:
                    await asyncio.sleep(self.delay_s)
                if isinstance(item, ProviderError):
                    raise item
                yield item
        finally:
            self.closed += 1


class MemoryResponseCache:
    """A ``ResponseCache`` in a dict, recording each TTL it was given. ``fail`` makes it
    behave as the Redis one does when Redis is down: every read misses, writes are lost."""

    def __init__(self) -> None:
        self.entries: dict[str, CachedCompletion] = {}
        self.ttls: dict[str, int] = {}
        self.fail = False

    async def get(self, key: str) -> CachedCompletion | None:
        return None if self.fail else self.entries.get(key)

    async def put(self, key: str, entry: CachedCompletion, *, ttl_s: int) -> None:
        if not self.fail:
            self.entries[key] = entry
            self.ttls[key] = ttl_s


class MemoryIdempotencyStore:
    """An ``IdempotencyStore`` in a dict, with the Lua scripts' semantics and each TTL it
    was given. ``fail`` makes every call raise, as Redis being down does."""

    def __init__(self) -> None:
        self.records: dict[str, str] = {}
        self.ttls_ms: dict[str, int] = {}
        self.fail = False

    def _check(self) -> None:
        if self.fail:
            raise RedisConnectionError("Redis is down")

    async def claim(self, key: str, record: str, *, ttl_ms: int) -> str | None:
        self._check()
        if key in self.records:
            return self.records[key]
        self.records[key] = record
        self.ttls_ms[key] = ttl_ms
        return None

    async def finish(self, key: str, claim: str, record: str | None, *, ttl_ms: int) -> bool:
        self._check()
        if self.records.get(key) != claim:
            return False
        if record is None:
            del self.records[key]
            del self.ttls_ms[key]
        else:
            self.records[key] = record
            self.ttls_ms[key] = ttl_ms
        return True


class FakeClock:
    """A ``Clock`` whose time moves only when a test calls ``advance``.

    Starts at an arbitrary non-zero time, like the real monotonic clock, so no code can
    get away with assuming the clock starts at 0.
    """

    def __init__(self, start: float = 1_000.0) -> None:
        self.now = start

    def monotonic(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        if seconds < 0:
            msg = "a monotonic clock never goes backwards"
            raise ValueError(msg)
        self.now += seconds


class FakeKeyStore:
    """A ``KeyStore`` in memory, counting lookups and recording ``touch`` calls."""

    def __init__(self) -> None:
        self.rows: dict[str, StoredKey] = {}
        self.finds = 0
        self.touches: list[tuple[uuid.UUID, datetime]] = []
        self.touch_error: Exception | None = None
        self.touch_gate: asyncio.Event | None = None  # when set, touch waits for it

    def issue(
        self,
        pepper: SecretStr,
        *,
        env: Environment = "test",
        tenant_name: str = "acme",
        tenant_id: uuid.UUID | None = None,
        expires_at: datetime | None = None,
        revoked_at: datetime | None = None,
        aliases: frozenset[str] = frozenset({ALL_ALIASES}),
        is_admin: bool = False,
        rpm_limit: int | None = None,
        budgets: tuple[Budget, ...] = (),
    ) -> tuple[str, StoredKey]:
        """Create a key the way the CLI will: return the plain key and the stored row."""
        key = generate_api_key(env)
        row = StoredKey(
            key_id=uuid.uuid4(),
            prefix=key.prefix,
            key_hash=hash_api_key(key, pepper),
            tenant_id=tenant_id or uuid.uuid4(),
            tenant_name=tenant_name,
            expires_at=expires_at,
            revoked_at=revoked_at,
            aliases=aliases,
            is_admin=is_admin,
            rpm_limit=rpm_limit,
            budgets=budgets,
        )
        self.rows[key.prefix] = row
        return key.plaintext(), row

    async def find(self, prefix: str) -> StoredKey | None:
        self.finds += 1
        return self.rows.get(prefix)

    async def touch(self, key_id: uuid.UUID, at: datetime) -> None:
        if self.touch_gate is not None:
            await self.touch_gate.wait()
        if self.touch_error is not None:
            raise self.touch_error
        self.touches.append((key_id, at))


def closed_port() -> int:
    """A local port nothing listens on: connecting to it is refused."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port: int = sock.getsockname()[1]
    return port
