"""Shared FastAPI dependencies."""

from collections.abc import AsyncIterator, Mapping
from typing import Annotated

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from gateway.auth.authenticator import Authenticator
from gateway.auth.principal import Principal
from gateway.core.clock import Clock
from gateway.core.context import RequestContext, current_request_context
from gateway.core.deadline import DEADLINE_HEADER, Deadline, parse_deadline_header
from gateway.core.errors import PermissionDeniedError
from gateway.cost import PriceTable
from gateway.providers import Provider
from gateway.resilience.breaker import BreakerRegistry
from gateway.resilience.bulkhead import Bulkheads
from gateway.resilience.executor import Executor
from gateway.resilience.retry_budget import RetryBudgets
from gateway.routing import Router
from gateway.settings import Settings


async def app_settings(request: Request) -> Settings:
    """The Settings this app was built with (``create_app`` stores them on ``app.state``)."""
    settings: Settings = request.app.state.settings
    return settings


SettingsDep = Annotated[Settings, Depends(app_settings)]


async def get_providers(request: Request) -> Mapping[str, Provider]:
    """The provider adapters by name, built in the lifespan.

    A dependency, not a direct ``app.state`` lookup in the route, so tests can swap it:
    ``app.dependency_overrides[get_providers] = lambda: {"mock": FakeProvider()}``.
    """
    providers: Mapping[str, Provider] = request.app.state.providers
    return providers


ProvidersDep = Annotated[Mapping[str, Provider], Depends(get_providers)]


async def get_router(request: Request) -> Router:
    router: Router = request.app.state.router
    return router


RouterDep = Annotated[Router, Depends(get_router)]


async def get_prices(request: Request) -> PriceTable:
    """The price table loaded at startup. Tests swap it for prices of their own."""
    prices: PriceTable = request.app.state.prices
    return prices


PricesDep = Annotated[PriceTable, Depends(get_prices)]


async def request_context() -> RequestContext:
    """This request's context, created by ``RequestContextMiddleware``."""
    context = current_request_context()
    if context is None:  # only if the middleware was not installed
        msg = "RequestContextMiddleware is not installed"
        raise RuntimeError(msg)
    return context


RequestContextDep = Annotated[RequestContext, Depends(request_context)]


async def get_clock(request: Request) -> Clock:
    """The app's clock. Tests swap it: ``app.dependency_overrides[get_clock] = ...``."""
    clock: Clock = request.app.state.clock
    return clock


ClockDep = Annotated[Clock, Depends(get_clock)]


async def request_deadline(
    request: Request, settings: SettingsDep, clock: ClockDep, context: RequestContextDep
) -> Deadline:
    """This request's deadline, from ``X-Request-Deadline`` or the configured default.

    Also stored on the request context, where the rest of the call path finds it. The
    clock starts here, after the body has been read: for the bodies we accept (a few
    MiB at most, see ``BodySizeLimitMiddleware``) that read is short next to a model call.
    """
    budget_s = parse_deadline_header(
        request.headers.get(DEADLINE_HEADER),
        default_s=settings.deadline.default_s,
        max_s=settings.deadline.max_s,
    )
    deadline = Deadline.after(budget_s, clock=clock)
    context.deadline = deadline
    return deadline


DeadlineDep = Annotated[Deadline, Depends(request_deadline)]


async def get_breakers(request: Request) -> BreakerRegistry:
    """The app's circuit breakers, shared by all requests. Tests override it to use a
    small window or a fake clock."""
    breakers: BreakerRegistry = request.app.state.breakers
    return breakers


BreakersDep = Annotated[BreakerRegistry, Depends(get_breakers)]


async def get_retry_budgets(request: Request) -> RetryBudgets:
    """The app's retry budgets, shared by all requests. Tests override it to use a small
    budget or a fake clock."""
    budgets: RetryBudgets = request.app.state.retry_budgets
    return budgets


RetryBudgetsDep = Annotated[RetryBudgets, Depends(get_retry_budgets)]


async def get_bulkheads(request: Request) -> Bulkheads:
    """The app's bulkheads, shared by all requests. Tests override it to use small ones."""
    bulkheads: Bulkheads = request.app.state.bulkheads
    return bulkheads


BulkheadsDep = Annotated[Bulkheads, Depends(get_bulkheads)]


async def get_executor(
    providers: ProvidersDep,
    routes: RouterDep,
    clock: ClockDep,
    context: RequestContextDep,
    breakers: BreakersDep,
    budgets: RetryBudgetsDep,
    bulkheads: BulkheadsDep,
) -> Executor:
    """A fresh executor for this request, with the routing config's retry settings and
    the app's breakers, retry budgets and bulkheads.

    Tests override it to inject a seeded or instant backoff.
    """
    return Executor(
        providers,
        routes.config.retry,
        clock=clock,
        context=context,
        breakers=breakers,
        budgets=budgets,
        bulkheads=bulkheads,
    )


ExecutorDep = Annotated[Executor, Depends(get_executor)]


async def get_session(request: Request) -> AsyncIterator[AsyncSession]:
    """A database session for this request, closed when the request is done.

    One session is one unit of work. Nothing commits implicitly: a route that writes
    calls ``await session.commit()``, and whatever it left uncommitted is rolled back
    when the session closes, so a request that fails halfway leaves no partial writes.
    """
    sessions: async_sessionmaker[AsyncSession] = request.app.state.db_sessions
    async with sessions() as session:
        yield session


SessionDep = Annotated[AsyncSession, Depends(get_session)]


async def get_authenticator(request: Request) -> Authenticator:
    """The app's authenticator. Tests swap it for one backed by an in-memory key store."""
    authenticator: Authenticator = request.app.state.authenticator
    return authenticator


AuthenticatorDep = Annotated[Authenticator, Depends(get_authenticator)]

# auto_error=False: without a usable header we still answer with our own 401 envelope,
# not FastAPI's 403. Declaring it here also documents the scheme in the OpenAPI schema.
_bearer = HTTPBearer(auto_error=False, description="A gateway API key: `gw_<env>_...`.")


async def authenticate(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
    authenticator: AuthenticatorDep,
    context: RequestContextDep,
) -> Principal:
    """The caller, from ``Authorization: Bearer <key>``, or a 401.

    Installed on every ``/v1`` router in ``create_app``, so no route can forget it. A
    route that needs the caller takes ``PrincipalDep``: FastAPI runs a dependency once
    per request, so that costs nothing extra.
    """
    presented = None if credentials is None else credentials.credentials.strip()
    principal = await authenticator.authenticate(presented)
    context.principal = principal
    return principal


PrincipalDep = Annotated[Principal, Depends(authenticate)]


async def require_admin(principal: PrincipalDep) -> Principal:
    """The caller, if its key is an admin key; otherwise 403 ``permission_denied``.

    For management endpoints: ``dependencies=[Depends(require_admin)]``, or take
    ``AdminDep`` to also get the caller.
    """
    if not principal.scopes.admin:
        raise PermissionDeniedError("This endpoint needs an admin API key.")
    return principal


AdminDep = Annotated[Principal, Depends(require_admin)]
