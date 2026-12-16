"""Turn a presented API key into a ``Principal``, or refuse it.

The hot path costs a regex and an HMAC when the key's row is cached, and one indexed
query when it isn't. Recording ``last_used_at`` never delays a request: it is written in
a background task, at most once per key per interval.
"""

import asyncio
import uuid
from collections.abc import Callable
from datetime import UTC, datetime

from gateway.auth.keys import MalformedApiKeyError, parse_api_key, verify_api_key
from gateway.auth.principal import Principal, Scopes
from gateway.auth.store import KeyStore, StoredKey
from gateway.core.clock import SYSTEM_CLOCK, Clock
from gateway.core.errors import AuthenticationError
from gateway.core.logging import get_logger
from gateway.core.ttl_cache import TTLCache
from gateway.settings import AuthSettings, Environment

log = get_logger("gateway.auth")

MISSING = "Missing API key: send it as 'Authorization: Bearer <key>'."
INVALID = "Invalid API key."
REVOKED = "This API key has been revoked."
EXPIRED = "This API key has expired."


def utc_now() -> datetime:
    return datetime.now(UTC)


class Authenticator:
    """Shared by every request for the app's life; it owns the cache and the background
    ``last_used_at`` writes, and ``aclose()`` waits for those on shutdown."""

    def __init__(
        self,
        store: KeyStore,
        settings: AuthSettings,
        *,
        env: Environment,
        clock: Clock = SYSTEM_CLOCK,
        now: Callable[[], datetime] = utc_now,
    ) -> None:
        self._store = store
        self._settings = settings
        self._env = env
        self._now = now
        # Rows by prefix. Revoking a key takes effect within cache_ttl_s.
        self._rows: TTLCache[str, StoredKey] = TTLCache(
            ttl_s=settings.cache_ttl_s, max_size=settings.cache_max_keys, clock=clock
        )
        # Keys whose last_used_at was written recently enough not to write it again.
        self._touched: TTLCache[uuid.UUID, bool] = TTLCache(
            ttl_s=settings.last_used_interval_s, max_size=settings.cache_max_keys, clock=clock
        )
        # Strong references to the background writes. The event loop keeps only weak
        # ones: a task nothing else refers to can be garbage-collected mid-flight.
        self._tasks: set[asyncio.Task[None]] = set()

    async def authenticate(self, presented: str | None) -> Principal:
        """The caller's principal, or ``AuthenticationError`` (401).

        Every failure before the hash check has the same message, so a caller learns
        nothing about which keys exist. Only someone holding the right secret is told
        that it is revoked or expired.
        """
        if not presented:
            raise AuthenticationError(MISSING)
        try:
            key = parse_api_key(presented)
        except MalformedApiKeyError:
            raise AuthenticationError(INVALID) from None
        if key.env != self._env:  # a dev key sent to prod, or the other way round
            raise AuthenticationError(INVALID)

        row = self._rows.get(key.prefix)
        if row is None:
            row = await self._store.find(key.prefix)
            if row is None:
                raise AuthenticationError(INVALID)
            self._rows.put(key.prefix, row)

        if not verify_api_key(key, row.key_hash, self._settings.key_pepper):
            raise AuthenticationError(INVALID)
        now = self._now()
        if row.revoked_at is not None and row.revoked_at <= now:
            raise AuthenticationError(REVOKED)
        if row.expires_at is not None and row.expires_at <= now:
            raise AuthenticationError(EXPIRED)

        self._record_use(row.key_id, now)
        return Principal(
            tenant_id=row.tenant_id,
            tenant_name=row.tenant_name,
            key_id=row.key_id,
            key_prefix=row.prefix,
            scopes=Scopes(aliases=row.aliases, admin=row.is_admin),
            rpm_limit=row.rpm_limit,
            budgets=row.budgets,
        )

    def _record_use(self, key_id: uuid.UUID, at: datetime) -> None:
        if key_id in self._touched:
            return
        self._touched.put(key_id, True)
        task = asyncio.create_task(self._store.touch(key_id, at), name=f"touch-key-{key_id}")
        self._tasks.add(task)
        task.add_done_callback(self._finished)

    def _finished(self, task: asyncio.Task[None]) -> None:
        self._tasks.discard(task)
        # Read the outcome, or asyncio logs "exception was never retrieved" at exit. A
        # failed write is logged, never raised: it already missed its request.
        if not task.cancelled() and (error := task.exception()) is not None:
            log.warning("last_used_at update failed", task=task.get_name(), error=repr(error))

    @property
    def pending_writes(self) -> int:
        return len(self._tasks)

    async def aclose(self) -> None:
        """On shutdown: let the last ``last_used_at`` writes finish before the database
        pool closes under them."""
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
