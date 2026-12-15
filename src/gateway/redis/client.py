"""The one Redis client the app shares: a connection pool, created once in the lifespan.

Rate limits, budgets, the cache and the usage stream all go through it, so its pool
size and timeouts are decided in one place.
"""

from redis.asyncio import BlockingConnectionPool, Redis
from redis.asyncio.retry import Retry
from redis.backoff import NoBackoff

from gateway.settings import RedisSettings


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
    # from_pool: the client owns the pool, so closing the client closes its connections.
    return Redis.from_pool(pool)


async def ping_redis(client: Redis) -> None:
    """Raise unless Redis answers. The readiness probe for Redis."""
    await client.ping()
