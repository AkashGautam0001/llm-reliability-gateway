"""The shared outbound HTTP client."""

import httpx2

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
