"""Per-request context that follows the request through every await."""

from contextvars import ContextVar

# Each request runs in its own asyncio task, and every task gets its own copy of the
# context, so concurrent requests never see each other's id.
request_id_var: ContextVar[str | None] = ContextVar("request_id", default=None)


def get_request_id() -> str | None:
    return request_id_var.get()
