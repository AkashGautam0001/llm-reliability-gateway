"""Shared FastAPI dependencies."""

from typing import Annotated

from fastapi import Depends, Request

from gateway.settings import Settings


def app_settings(request: Request) -> Settings:
    """The Settings this app was built with (``create_app`` stores them on ``app.state``)."""
    settings: Settings = request.app.state.settings
    return settings


SettingsDep = Annotated[Settings, Depends(app_settings)]
