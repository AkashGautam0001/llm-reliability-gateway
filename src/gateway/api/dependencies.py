"""Shared FastAPI dependencies."""

from collections.abc import Mapping
from typing import Annotated

from fastapi import Depends, Request

from gateway.core.context import RequestContext, current_request_context
from gateway.providers import Provider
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


async def request_context() -> RequestContext:
    """This request's context, created by ``RequestContextMiddleware``."""
    context = current_request_context()
    if context is None:  # only if the middleware was not installed
        msg = "RequestContextMiddleware is not installed"
        raise RuntimeError(msg)
    return context


RequestContextDep = Annotated[RequestContext, Depends(request_context)]
