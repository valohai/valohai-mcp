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
