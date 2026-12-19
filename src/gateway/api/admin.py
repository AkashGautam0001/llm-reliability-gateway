"""Management endpoints, for admin keys only."""

from fastapi import APIRouter, Depends

from gateway.api.dependencies import AdminDep, ConfigManagerDep, MetricsDep, require_admin
from gateway.core.errors import InvalidConfigError
from gateway.core.logging import get_logger
from gateway.cost import PricingConfigError
from gateway.routing import RoutingConfigError
from gateway.schemas.admin import ConfigReload, VersionChange

router = APIRouter(prefix="/v1/admin", tags=["admin"], dependencies=[Depends(require_admin)])

log = get_logger("gateway.config")


@router.post("/config/reload")
async def reload_config(
    manager: ConfigManagerDep, caller: AdminDep, metrics: MetricsDep
) -> ConfigReload:
    """Read the routing and pricing files again, and switch to them without a restart.

    All or nothing: if either file has a problem, the answer is 422 ``invalid_config``
    listing it, and the config in use stays. Only the instance that answers reloads.
    """
    try:
        old, new = await manager.reload()
    except (RoutingConfigError, PricingConfigError) as error:
        metrics.config_reload("rejected")
        log.warning(
            "config_reload_rejected",
            key_prefix=caller.key_prefix,
            routing_version=manager.current.router.config.version,  # still in use
            pricing_version=manager.current.prices.version,
            reason=str(error),
        )
        raise InvalidConfigError(f"The config in use was kept. {error}") from None
    routing = VersionChange(version=new.router.config.version, previous=old.router.config.version)
    pricing = VersionChange(version=new.prices.version, previous=old.prices.version)
    metrics.config_reload("ok")
    log.info(
        "config_reloaded",
        key_prefix=caller.key_prefix,
        routing_version=routing.version,
        previous_routing_version=routing.previous,
        pricing_version=pricing.version,
        previous_pricing_version=pricing.previous,
    )
    return ConfigReload(routing=routing, pricing=pricing)
