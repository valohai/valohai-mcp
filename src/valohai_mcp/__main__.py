from valohai_mcp.server import create_server
from valohai_mcp.settings import Settings


def main() -> None:
    settings = Settings.from_env()
    create_server(settings).run(transport="http", host=settings.host, port=settings.port)


if __name__ == "__main__":
    main()
