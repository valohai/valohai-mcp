from valohai_mcp.server import create_server, http_options
from valohai_mcp.settings import Settings


def main() -> None:
    settings = Settings.from_env()
    # TODO remove once the server is ready for app.valohai.com
    if settings.valohai_url == "https://app.valohai.com":
        raise SystemExit(
            "Not connecting to app.valohai.com yet. Set VALOHAI_HOST to another installation, e.g. http://localhost."
        )
    create_server(settings).run(transport="http", host=settings.host, port=settings.port, **http_options(settings))


if __name__ == "__main__":
    main()
