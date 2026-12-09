"""Shared FastAPI dependencies."""

from typing import Annotated

from fastapi import Depends, Request

from gateway.providers import Provider
from gateway.settings import Settings


async def app_settings(request: Request) -> Settings:
    """The Settings this app was built with (``create_app`` stores them on ``app.state``)."""
    settings: Settings = request.app.state.settings
    return settings


SettingsDep = Annotated[Settings, Depends(app_settings)]


async def get_provider(request: Request) -> Provider:
    """The provider for this request. Hard-wired to the mock until the router (T24).

    A dependency, not a direct ``app.state`` lookup in the route, so tests can swap it:
    ``app.dependency_overrides[get_provider] = lambda: FakeProvider()``.
    """
    providers: dict[str, Provider] = request.app.state.providers
    return providers["mock"]


ProviderDep = Annotated[Provider, Depends(get_provider)]
