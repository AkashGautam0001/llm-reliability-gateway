"""``/v1/models`` responses, in OpenAI's shape (what ``client.models.list()`` parses)."""

from typing import Literal

from pydantic import BaseModel, Field


class Model(BaseModel):
    id: str = Field(description="The alias to send as `model` in a chat completion.")
    object: Literal["model"] = "model"
    created: int = Field(description="Unix time at which the alias became available.")
    owned_by: str


class ModelList(BaseModel):
    object: Literal["list"] = "list"
    data: list[Model]
