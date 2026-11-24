from fastmcp import FastMCP

from valohai_mcp.auth import create_auth_provider
from valohai_mcp.settings import Settings

INSTRUCTIONS = """
Tools for the Valohai MLOps platform, acting as the signed-in Valohai user.
"""


def create_server(settings: Settings) -> FastMCP:
    return FastMCP("Valohai", instructions=INSTRUCTIONS.strip(), auth=create_auth_provider(settings))
