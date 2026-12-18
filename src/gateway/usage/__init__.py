"""The usage pipeline: one event per chat request, from the gateway to PostgreSQL.

The gateway publishes each request's event to a Redis stream once the response is done
(``RedisUsagePublisher``), so recording usage never slows or fails a request. A worker
reads the stream and writes the events to the ``usage_events`` table.

Which requests have an event: every chat request that names a model the caller may
use, whatever its outcome (an answer, an error, a cache hit, an idempotent replay, a
stream cut short). Not requests refused before that: no key, a bad body, the
requests-per-minute limit, an alias outside the key's scope or one that doesn't exist.
Those used nothing.
"""

from gateway.usage.events import UsageEvent
from gateway.usage.publisher import PublisherStats, RedisUsagePublisher, UsageSink

__all__ = ["PublisherStats", "RedisUsagePublisher", "UsageEvent", "UsageSink"]
