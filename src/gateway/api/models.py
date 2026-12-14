"""``GET /v1/models`` and ``GET /v1/models/{model}``: the aliases clients can use.

Clients see aliases (``fast``, ``smart``), never the provider models behind them: which
provider serves an alias is the gateway's decision and may change without notice.
"""

from fastapi import APIRouter

from gateway.api.dependencies import PrincipalDep, RouterDep
from gateway.routing import Router
from gateway.schemas.models import Model, ModelList

router = APIRouter(tags=["models"])

OWNED_BY = "llm-reliability-gateway"


def _model(routes: Router, alias: str) -> Model:
    return Model(id=alias, created=routes.loaded_at, owned_by=OWNED_BY)


@router.get("/v1/models")
async def list_models(routes: RouterDep, principal: PrincipalDep) -> ModelList:
    """List the model aliases this key may use, sorted by name. Others are left out, so
    a key never learns what it can't call."""
    visible = principal.scopes.visible(routes.aliases)
    return ModelList(data=[_model(routes, alias) for alias in visible])


@router.get("/v1/models/{model}")
async def retrieve_model(model: str, routes: RouterDep, principal: PrincipalDep) -> Model:
    """Describe one alias: 403 ``alias_not_allowed`` if the key may not use it (checked
    first, so existence isn't revealed), else 404 ``model_not_found`` if there is none."""
    principal.scopes.require_alias(model)
    routes.alias(model)
    return _model(routes, model)
