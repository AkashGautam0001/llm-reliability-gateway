"""``GET /v1/models`` and ``GET /v1/models/{model}``: the aliases clients can use.

Clients see aliases (``fast``, ``smart``), never the provider models behind them: which
provider serves an alias is the gateway's decision and may change without notice. Later
(T54) the list is filtered to what the caller's API key may use.
"""

from fastapi import APIRouter

from gateway.api.dependencies import RouterDep
from gateway.routing import Router
from gateway.schemas.models import Model, ModelList

router = APIRouter(tags=["models"])

OWNED_BY = "llm-reliability-gateway"


def _model(routes: Router, alias: str) -> Model:
    return Model(id=alias, created=routes.loaded_at, owned_by=OWNED_BY)


@router.get("/v1/models")
async def list_models(routes: RouterDep) -> ModelList:
    """List the model aliases this gateway serves, sorted by name."""
    return ModelList(data=[_model(routes, alias) for alias in routes.aliases])


@router.get("/v1/models/{model}")
async def retrieve_model(model: str, routes: RouterDep) -> Model:
    """Describe one alias; 404 ``model_not_found`` if it doesn't exist."""
    routes.alias(model)
    return _model(routes, model)
