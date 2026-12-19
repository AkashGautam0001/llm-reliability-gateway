"""``POST /v1/admin/config/reload``: its response."""

from pydantic import BaseModel


class VersionChange(BaseModel):
    version: int  # in use from now on
    previous: int


class ConfigReload(BaseModel):
    routing: VersionChange
    pricing: VersionChange
