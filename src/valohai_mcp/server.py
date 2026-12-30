from typing import Any
from urllib.parse import urlsplit

from fastmcp import FastMCP
from starlette.requests import Request
from starlette.responses import PlainTextResponse

from valohai_mcp import prompts
from valohai_mcp.auth import create_auth_provider
from valohai_mcp.settings import Settings
from valohai_mcp.tools import context, executions, pipelines, project_creation, project_settings, projects, runs

INSTRUCTIONS = """
Tools for the Valohai MLOps platform, acting as the signed-in Valohai user.
Executions are runs of one step of a project's valohai.yaml.
To run a step of the user's repository: find_project, list_steps, then start_execution (dry_run first, and confirm
with the user), follow it with get_execution_status, and summarize get_execution_report once it has finished.
For pipelines, use list_pipelines or connect steps from list_steps in a one-off run. For uploaded code pass
get_context's code.commit verbatim (including the leading ~); both lists default to Git commits. Preview with
start_pipeline and confirm before starting unless the user already specified the run. Follow the pipeline
with get_pipeline_status, then get_pipeline_report for all nodes and their outputs.
"""


def create_server(settings: Settings) -> FastMCP:
    # token mode: clients don't authenticate
    auth = None if settings.valohai_token else create_auth_provider(settings)
    mcp = FastMCP("Valohai", instructions=INSTRUCTIONS.strip(), auth=auth)
    context.register(mcp, settings=settings)
    executions.register(mcp, settings=settings)
    projects.register(mcp, settings=settings)
    project_settings.register(mcp, settings=settings)
    project_creation.register(mcp, settings=settings)
    runs.register(mcp, settings=settings)
    pipelines.register(mcp, settings=settings)
    prompts.register(mcp)

    @mcp.custom_route("/health", methods=["GET"])
    async def health(request: Request) -> PlainTextResponse:  # ruff: ignore[unused-async]  # custom_route wants async
        """Liveness check for probes."""
        return PlainTextResponse("OK")

    return mcp


def http_options(settings: Settings) -> dict[str, Any]:
    """Options for `FastMCP.run()` and `http_app()`: refuse requests whose Host or Origin isn't this server.

    This stops web pages from calling a server on localhost through the user's browser, directly or by DNS
    rebinding. FastMCP always allows localhost, 127.0.0.1 and ::1; the public URL's host is added for proxies
    and tunnels.
    """
    return {"host_origin_protection": True, "allowed_hosts": [urlsplit(settings.public_url).hostname]}
