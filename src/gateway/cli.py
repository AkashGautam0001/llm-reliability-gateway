"""``gateway``: the admin command line. Tenants, keys, budgets and config checks.

    gateway tenants create acme
    gateway keys create --tenant acme --name ci --alias fast --rpm 120
    gateway keys list --tenant acme
    gateway keys revoke 3f9a1c0b7d2e
    gateway budgets set --tenant acme --period monthly --limit-usd 500
    gateway budgets set --tenant acme --key 3f9a1c0b7d2e --period daily --limit-usd 25
    gateway budgets list --tenant acme
    gateway budgets remove --tenant acme --period monthly
    gateway worker usage
    gateway config validate config/routing.yaml --pricing config/pricing.yaml

``config validate`` only reads the files it is given. The rest talks to the database in
the settings (``GATEWAY_DATABASE__DSN``), and issues keys for the configured
``GATEWAY_ENV``, hashed with ``GATEWAY_AUTH__KEY_PEPPER``: run it with the same
environment as the gateway the keys are for. In compose:
``docker compose exec gateway gateway keys list``.

Output for scripts goes to stdout (a new key, the list); messages go to stderr.
"""

import asyncio
import contextlib
import getpass
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Annotated, NoReturn

import typer
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.admin import service
from gateway.admin.service import AdminError, BudgetInfo, KeyInfo
from gateway.core.budgets import BudgetPeriod
from gateway.core.logging import configure_logging
from gateway.cost import PricingConfigError, load_price_table
from gateway.db import create_db_engine, create_session_factory
from gateway.live_config import unpriced_models
from gateway.providers import PROVIDER_NAMES
from gateway.routing import RoutingConfigError, load_routing_config
from gateway.settings import get_settings
from gateway.usage.worker import run_usage_worker

app = typer.Typer(
    help="Administer the LLM reliability gateway.",
    no_args_is_help=True,
    add_completion=False,
)
tenants = typer.Typer(help="Manage tenants.", no_args_is_help=True)
keys = typer.Typer(help="Issue, list and revoke API keys.", no_args_is_help=True)
app.add_typer(tenants, name="tenants")
budgets = typer.Typer(
    help="Cap what a tenant or a key may spend per day or month.", no_args_is_help=True
)
worker = typer.Typer(help="Run the gateway's background workers.", no_args_is_help=True)
app.add_typer(keys, name="keys")
app.add_typer(budgets, name="budgets")
app.add_typer(worker, name="worker")
config = typer.Typer(help="Check the gateway's config files.", no_args_is_help=True)
app.add_typer(config, name="config")


def default_actor() -> str:
    try:
        return f"cli:{getpass.getuser()}"
    except Exception:  # no user name in this environment (e.g. a bare container uid)
        return "cli:unknown"


Actor = Annotated[
    str,
    typer.Option(
        default_factory=default_actor,
        show_default="cli:<your user name>",
        help="Who to record in the audit log.",
    ),
]


def run[T](work: Callable[[AsyncSession], Awaitable[T]]) -> T:
    """Run ``work`` in one session on a short-lived engine; turn refusals into exit 1."""
    settings = get_settings()

    async def main() -> T:
        engine = create_db_engine(settings.database)
        try:
            async with create_session_factory(engine)() as session:
                return await work(session)
        finally:
            await engine.dispose()

    try:
        return asyncio.run(main())
    except AdminError as error:
        fail(str(error))
    except (OSError, DBAPIError) as error:
        # The DSN carries a password: name the error, never the connection string.
        fail(f"cannot reach the database ({type(error).__name__}); is it running and migrated?")


def fail(message: str) -> NoReturn:
    typer.echo(f"error: {message}", err=True)
    raise typer.Exit(code=1)


# --- tenants ----------------------------------------------------------------------------------


@tenants.command("create")
def create_tenant(
    name: Annotated[str, typer.Argument(help="Unique tenant name, e.g. acme.")],
    actor: Actor,
) -> None:
    """Create a tenant. Prints its id."""
    tenant = run(lambda session: service.create_tenant(session, name, actor=actor))
    typer.echo(f"Created tenant {tenant.name!r}.", err=True)
    typer.echo(str(tenant.id))


# --- keys -------------------------------------------------------------------------------------


@keys.command("create")
def create_key(
    tenant: Annotated[str, typer.Option(help="The tenant that owns the key.")],
    name: Annotated[str, typer.Option(help="What the key is for, e.g. 'ci' or 'web-app'.")],
    actor: Actor,
    alias: Annotated[
        list[str] | None, typer.Option(help="A model alias the key may use. Repeatable.")
    ] = None,
    all_aliases: Annotated[
        bool, typer.Option("--all-aliases", help="Every alias, including future ones.")
    ] = False,
    admin: Annotated[bool, typer.Option("--admin", help="Allow the admin endpoints.")] = False,
    expires_in_days: Annotated[
        int | None, typer.Option(min=1, help="Expire the key after this many days.")
    ] = None,
    rpm: Annotated[
        int | None,
        typer.Option(min=1, help="Requests per minute for this key. Default: the gateway's."),
    ] = None,
) -> None:
    """Issue a key. It is printed once, to stdout, and never stored."""
    if alias and all_aliases:
        fail("give either --alias or --all-aliases, not both")
    settings = get_settings()
    expires_at = (
        None if expires_in_days is None else datetime.now(UTC) + timedelta(days=expires_in_days)
    )
    issued = run(
        lambda session: service.create_key(
            session,
            tenant_name=tenant,
            name=name,
            aliases=alias or (),
            all_aliases=all_aliases,
            admin=admin,
            expires_at=expires_at,
            rpm_limit=rpm,
            env=settings.env,
            pepper=settings.auth.key_pepper,
            actor=actor,
        )
    )
    scopes = ", ".join(sorted(issued.aliases)) or "none"
    expiry = "never" if issued.expires_at is None else issued.expires_at.isoformat()
    rpm_text = "default" if issued.rpm_limit is None else str(issued.rpm_limit)
    typer.echo(
        f"Created key {issued.key} for tenant {issued.tenant_name!r} "
        f"(aliases: {scopes}; admin: {'yes' if issued.admin else 'no'}; "
        f"rpm: {rpm_text}; expires: {expiry}).",
        err=True,
    )
    typer.echo("Store it now: it is shown only this once and can't be recovered.", err=True)
    typer.echo(issued.plaintext)


@keys.command("revoke")
def revoke_key(
    prefix: Annotated[str, typer.Argument(help="The key's prefix, from 'keys list'.")],
    actor: Actor,
) -> None:
    """Revoke a key. Running gateways refuse it within their auth cache TTL."""
    now = datetime.now(UTC)
    run(lambda session: service.revoke_key(session, prefix, now=now, actor=actor))
    ttl = get_settings().auth.cache_ttl_s
    typer.echo(f"Revoked key {prefix}. Gateways refuse it within {ttl:g} s.", err=True)


def _when(value: datetime | None) -> str:
    return "-" if value is None else value.astimezone(UTC).strftime("%Y-%m-%d %H:%M")


@keys.command("list")
def list_keys(
    tenant: Annotated[str | None, typer.Option(help="Only this tenant's keys.")] = None,
) -> None:
    """List keys: prefixes and metadata only, never a secret."""
    found: list[KeyInfo] = run(lambda session: service.list_keys(session, tenant_name=tenant))
    if not found:
        typer.echo("No keys.", err=True)
        return
    now = datetime.now(UTC)
    header = (
        "PREFIX", "TENANT", "NAME", "STATUS", "ALIASES", "ADMIN", "RPM", "EXPIRES", "LAST USED"
    )  # fmt: skip
    rows = [
        (
            k.prefix,
            k.tenant_name,
            k.name,
            k.status(now),
            ",".join(k.aliases) or "-",
            "yes" if k.admin else "no",
            "default" if k.rpm_limit is None else str(k.rpm_limit),
            _when(k.expires_at),
            _when(k.last_used_at),
        )
        for k in found
    ]
    widths = [max(len(row[i]) for row in (header, *rows)) for i in range(len(header))]
    for row in (header, *rows):
        typer.echo("  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)))


# --- budgets ----------------------------------------------------------------------------------

BudgetTenant = Annotated[str, typer.Option(help="The tenant the budget belongs to.")]
BudgetKey = Annotated[
    str | None,
    typer.Option(
        "--key",
        help="A key prefix (from 'keys list'): cap that key alone. Default: the whole tenant.",
    ),
]
Period = Annotated[
    BudgetPeriod, typer.Option(help="Per UTC day (resets 00:00 UTC) or calendar month.")
]


def _scope_text(budget: BudgetInfo) -> str:
    who = f"key {budget.key_prefix}" if budget.key_prefix else "every key"
    return f"tenant {budget.tenant_name!r} ({who})"


@budgets.command("set")
def set_budget(
    tenant: BudgetTenant,
    period: Period,
    limit_usd: Annotated[str, typer.Option(help="The most it may spend, in USD, e.g. 25.")],
    actor: Actor,
    key: BudgetKey = None,
) -> None:
    """Create a budget, or change its limit. Gateways apply it within their auth cache TTL."""
    try:
        amount = service.parse_limit_usd(limit_usd)
    except AdminError as error:
        fail(str(error))
    budget = run(
        lambda session: service.set_budget(
            session,
            tenant_name=tenant,
            key_prefix=key,
            period=period,
            limit_usd=amount,
            actor=actor,
        )
    )
    change = "" if budget.previous_usd is None else f" (was {budget.previous_usd:f})"
    ttl = get_settings().auth.cache_ttl_s
    typer.echo(
        f"Budget for {_scope_text(budget)}: {budget.limit_usd:f} USD {period.value}{change}. "
        f"Gateways apply it within {ttl:g} s.",
        err=True,
    )


@budgets.command("remove")
def remove_budget(
    tenant: BudgetTenant, period: Period, actor: Actor, key: BudgetKey = None
) -> None:
    """Remove a budget: that scope's spending per period is then unlimited."""
    budget = run(
        lambda session: service.remove_budget(
            session, tenant_name=tenant, key_prefix=key, period=period, actor=actor
        )
    )
    typer.echo(f"Removed the {period.value} budget for {_scope_text(budget)}.", err=True)


@budgets.command("list")
def list_budgets(
    tenant: Annotated[str | None, typer.Option(help="Only this tenant's budgets.")] = None,
) -> None:
    """List budgets: who each caps, per what period, and its limit in USD."""
    found: list[BudgetInfo] = run(lambda session: service.list_budgets(session, tenant_name=tenant))
    if not found:
        typer.echo("No budgets: spending is unlimited.", err=True)
        return
    header = ("TENANT", "SCOPE", "KEY", "PERIOD", "LIMIT USD")
    rows = [
        (b.tenant_name, b.scope.value, b.key_prefix or "-", b.period.value, f"{b.limit_usd:f}")
        for b in found
    ]
    widths = [max(len(row[i]) for row in (header, *rows)) for i in range(len(header))]
    for row in (header, *rows):
        typer.echo("  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)))


# --- workers ----------------------------------------------------------------------------------


@worker.command("usage")
def usage_worker() -> None:
    """Write usage events from the Redis stream to PostgreSQL, until stopped (SIGTERM or
    Ctrl+C). Run one or more next to the gateway; they share the work."""
    settings = get_settings()
    configure_logging(settings.log)
    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(run_usage_worker(settings))


# --- config -----------------------------------------------------------------------------------


@config.command("validate")
def validate_config(
    file: Annotated[Path, typer.Argument(help="The routing config, e.g. config/routing.yaml.")],
    pricing: Annotated[
        Path | None, typer.Option(help="Also check this price table, and that it prices FILE.")
    ] = None,
) -> None:
    """Check a routing config as the gateway would, without one running. Exits 1, listing
    every problem, if it can't be used.

    Needs no environment, so it can't tell whether a provider's API key is set: a gateway
    without that key still refuses a config naming the provider.
    """
    try:
        routing = load_routing_config(file, known_providers=PROVIDER_NAMES)
        prices = None if pricing is None else load_price_table(pricing)
    except (RoutingConfigError, PricingConfigError) as error:
        fail(str(error))
    typer.echo(f"{file}: valid (version {routing.version}).", err=True)
    if prices is None:
        return
    typer.echo(f"{pricing}: valid (version {prices.version}).", err=True)
    for provider, model in unpriced_models(routing, prices):
        typer.echo(f"warning: {provider}/{model} has no price in force now.", err=True)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
