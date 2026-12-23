from fastmcp.utilities.logging import get_logger

from valohai_mcp.sentry import init_sentry
from valohai_mcp.server import create_server, http_options
from valohai_mcp.settings import Settings

logger = get_logger(__name__)


def main() -> None:
    settings = Settings.from_env()
    init_sentry(settings)
    if settings.valohai_token:
        logger.info("Token mode: calling %s with VALOHAI_TOKEN", settings.valohai_url)
    else:
        logger.info("OAuth mode: clients sign in to %s", settings.valohai_url)
    create_server(settings).run(transport="http", host=settings.host, port=settings.port, **http_options(settings))


if __name__ == "__main__":
    main()
