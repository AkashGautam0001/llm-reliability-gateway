"""Run the gateway with ``python -m gateway``, using host and port from the settings."""

from gateway.main import create_app
from gateway.server import serve
from gateway.settings import get_settings


def main() -> None:
    settings = get_settings()
    serve(create_app(settings), settings)


if __name__ == "__main__":
    main()
