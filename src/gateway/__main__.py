"""Run the gateway with ``python -m gateway``, using host and port from the settings."""

import uvicorn

from gateway.main import create_app
from gateway.settings import get_settings


def main() -> None:
    settings = get_settings()
    uvicorn.run(
        create_app(settings),
        host=settings.server.host,
        port=settings.server.port,
        log_level=settings.log.level.lower(),
        log_config=None,  # logging is configured by create_app, not by uvicorn
        access_log=False,  # RequestContextMiddleware writes the access line
    )


if __name__ == "__main__":
    main()
