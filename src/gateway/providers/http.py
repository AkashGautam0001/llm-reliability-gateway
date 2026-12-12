"""The shared outbound HTTP client."""

import httpx2

from gateway.providers.base import CallTimeouts
from gateway.settings import HttpClientSettings


def create_http_client(settings: HttpClientSettings) -> httpx2.AsyncClient:
    """One client for the whole app, created in the lifespan and shared by every adapter.

    A client owns a connection pool. Creating one per request would mean a new TCP
    connection and TLS handshake for every upstream call (tens of milliseconds each) and,
    under load, thousands of sockets left in TIME_WAIT.

    The timeout set here is only the default. Each adapter passes its provider's own read
    timeout on every request.
    """
    return httpx2.AsyncClient(
        limits=httpx2.Limits(
            max_connections=settings.max_connections,
            max_keepalive_connections=settings.max_keepalive_connections,
            keepalive_expiry=settings.keepalive_expiry_s,
        ),
        timeout=httpx2.Timeout(30.0, connect=settings.connect_timeout_s),
        # An upstream redirect is unexpected; following it could send our API key elsewhere.
        follow_redirects=False,
    )


def call_timeout(default: httpx2.Timeout, timeouts: CallTimeouts | None) -> httpx2.Timeout:
    """The httpx timeout for one call: ``default`` (the adapter's), or ``timeouts``.

    The pool wait counts as connecting: either way no request has been sent yet, so
    giving up fast and trying another candidate is safe. Writing gets the read limit.
    """
    if timeouts is None:
        return default
    return httpx2.Timeout(timeouts.read_s, connect=timeouts.connect_s, pool=timeouts.connect_s)
