from typing import Any
from urllib.parse import urlsplit

from fastmcp import FastMCP

from valohai_mcp import prompts
from valohai_mcp.auth import create_auth_provider
from valohai_mcp.settings import Settings
from valohai_mcp.tools import executions

INSTRUCTIONS = """
Tools for the Valohai MLOps platform, acting as the signed-in Valohai user.
Executions are runs of one step of a project's valohai.yaml.
"""


def create_server(settings: Settings) -> FastMCP:
    mcp = FastMCP("Valohai", instructions=INSTRUCTIONS.strip(), auth=create_auth_provider(settings))
    executions.register(mcp, valohai_url=settings.valohai_url)
    prompts.register(mcp)
    return mcp


def http_options(settings: Settings) -> dict[str, Any]:
    """Options for `FastMCP.run()` and `http_app()`: refuse requests whose Host or Origin isn't this server.

    This stops web pages from calling a server on localhost through the user's browser, directly or by DNS
    rebinding. FastMCP always allows localhost, 127.0.0.1 and ::1; the public URL's host is added for proxies
    and tunnels.
    """
    return {"host_origin_protection": True, "allowed_hosts": [urlsplit(settings.public_url).hostname]}
