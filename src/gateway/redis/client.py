"""The one Redis client the app shares: a connection pool, created once in the lifespan.

Rate limits, budgets, the cache and the usage stream all go through it, so its pool
size and timeouts are decided in one place.
"""

import asyncio

from redis.asyncio import BlockingConnectionPool, Connection, Redis, SSLConnection
from redis.asyncio.connection import AbstractConnection
from redis.asyncio.retry import Retry
from redis.backoff import NoBackoff
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import TimeoutError as RedisTimeoutError

from gateway.names import NameCheck
from gateway.settings import RedisSettings

_name_resolves = NameCheck()


class _CheckedName(Connection):
    """Checks Redis's name before connecting, so that a Redis whose name is gone can't hold
    up the lookups of providers (see ``NameCheck``)."""

    async def connect(self) -> None:
        if not self.is_connected:
            try:
                async with asyncio.timeout(self.socket_connect_timeout):
                    await _name_resolves(self.host, int(self.port))
            except TimeoutError as error:
                raise RedisTimeoutError(f"Timeout looking up {self.host}") from error
            except OSError as error:
                raise RedisConnectionError(f"Can't look up {self.host}: {error}") from error
        await super().connect()  # type: ignore[no-untyped-call]


class _CheckedNameTLS(_CheckedName, SSLConnection):
    pass


_CHECKED: dict[type[AbstractConnection], type[AbstractConnection]] = {
    Connection: _CheckedName,
    SSLConnection: _CheckedNameTLS,
}


def create_redis_client(settings: RedisSettings) -> Redis:
    """Build the client. Lazy: no connection is opened until the first command, so the
    gateway starts (and reports itself not ready) while Redis is still down."""
    # A blocking pool: when every connection is busy, a request waits up to
    # pool_timeout_s for one, instead of failing at once the way the default pool does.
    pool = BlockingConnectionPool.from_url(
        settings.dsn.get_secret_value(),
        max_connections=settings.max_connections,
        timeout=settings.pool_timeout_s,
        socket_connect_timeout=settings.connect_timeout_s,
        socket_timeout=settings.socket_timeout_s,
        # No retries inside the client: each caller has its own failure policy (fail
        # open for rate limits, fail closed for budgets), and hidden retries would only
        # multiply the time a request spends waiting on a Redis that is down.
        retry=Retry(NoBackoff(), retries=0),
    )
    # A unix socket (the third kind) has no name to check.
    pool.connection_class = _CHECKED.get(pool.connection_class, pool.connection_class)
    # from_pool: the client owns the pool, so closing the client closes its connections.
    return Redis.from_pool(pool)


async def ping_redis(client: Redis) -> None:
    """Raise unless Redis answers. The readiness probe for Redis."""
    await client.ping()
