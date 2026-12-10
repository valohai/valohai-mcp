import asyncio
import re
from typing import Literal, NotRequired, TypedDict
from urllib.parse import quote
from uuid import UUID
from weakref import WeakValueDictionary

import httpx
from fastmcp import FastMCP
from fastmcp.exceptions import ToolError

from valohai_mcp.api import JSONObject, ValohaiAPI, ValohaiAPIError
from valohai_mcp.auth import get_request_api
from valohai_mcp.settings import Settings
from valohai_mcp.tools.context import bounded, is_uuid
from valohai_mcp.tools.project_settings import CreationSettings, require_creation_remote
from valohai_mcp.tools.projects import match_by_remote, normalize_git_url

MAX_DIAGNOSTIC_LENGTH = 1000


class ProjectSetup(TypedDict):
    next: Literal["confirm", "check_repository", "check_settings"]
    message: str
    project_id: NotRequired[str]
    display_url: NotRequired[str]
    repository_settings_url: NotRequired[str]
    project_link_command: NotRequired[str]


async def ensure_remote_absent(api: ValohaiAPI, remote: str) -> None:
    matches, truncated = await match_by_remote(api, remote)
    if matches:
        raise ToolError(
            "PROJECT_REMOTE_EXISTS: use find_project to select the existing project; do not create another."
        )
    if truncated:
        raise ToolError("PROJECT_SEARCH_INCOMPLETE: not all repositories were searched; do not create a project.")


async def link_repository(api: ValohaiAPI, project: JSONObject, settings: CreationSettings) -> None:
    body: JSONObject = {"url": settings["git_remote_url"], "yaml_path": "valohai.yaml"}
    if branch := settings.get("default_branch"):
        body["ref"] = branch
    if (primary := project["repository"]) is None:  # No primary repository yet.
        await api.post("repositories/", {"project": project["id"], **body})
    else:
        await api.request("PATCH", f"repositories/{primary['id']}/", body=body)


def add_project_links(api: ValohaiAPI, project: JSONObject, result: ProjectSetup) -> None:
    # UI links can be null. Use the actual project name, which Valohai may have adjusted.
    urls = project["urls"] or {}
    display = (
        urls.get("display")
        or f"{api.base_url}/p/{quote(project['owner']['username'], safe='')}/{quote(project['name'], safe='')}/"
    )
    result.update(
        display_url=display,
        repository_settings_url=urls.get("display_repository") or f"{display.rstrip('/')}/settings/repository/",
    )


async def create_linked_project(api: ValohaiAPI, settings: CreationSettings) -> ProjectSetup:
    try:
        project = await api.post("projects/", {"name": settings["name"], "owner": settings["owner"]})
        project_id = str(UUID(project["id"]))  # Also used in the local CLI command.
    except (httpx.RequestError, ValohaiAPIError, KeyError, TypeError, ValueError) as e:
        if isinstance(e, ValohaiAPIError) and 400 <= e.status_code < 500:
            raise  # Keep Valohai's explanation (name collision, owner policy, read-only token, etc.).
        raise ToolError(
            f"Creation outcome unknown: {bounded(str(e), MAX_DIAGNOSTIC_LENGTH)}. Check by owner/name before retrying."
        ) from e
    result = ProjectSetup(
        project_id=project_id,
        project_link_command=f"vh project link {project_id}",
        next="check_repository",
        message="",
    )
    try:
        add_project_links(api, project, result)
        await link_repository(api, project, settings)
    except (ToolError, httpx.RequestError, KeyError, TypeError, ValueError) as e:
        result["message"] = (
            f"Check repository settings on the created project; do not recreate it. {bounded(str(e), MAX_DIAGNOSTIC_LENGTH)}"
        )
        return result
    result["message"] = "Repository linked. Fetch it in repository settings before running."
    overrides = {k: settings[k] for k in ("default_environment", "default_store") if settings[k] is not None}
    if overrides:
        try:
            await api.request("PATCH", f"project-settings/{project_id}/", body=overrides)
        except (ValohaiAPIError, httpx.RequestError, ValueError) as e:
            result["message"] += (
                f" Check approved defaults in project settings: {bounded(str(e), MAX_DIAGNOSTIC_LENGTH)}"
            )
            result["next"] = "check_settings"
    return result


def register(mcp: FastMCP, *, settings: Settings) -> None:
    server_settings = settings
    remote_locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()

    @mcp.tool
    async def create_project(settings: CreationSettings, dry_run: bool = True, confirmed: bool = False) -> ProjectSetup:
        """Create a project and link its pushed remote. Requires write access for the selected owner.
        Show the proposed settings and reasons and ask for approval first. Stop if there is no pushed remote.
        A dry run only checks the settings and for an existing project. To write, pass the approved settings,
        confirmed=true and dry_run=false. On partial setup, use the returned project ID; never retry creation.
        The optional vh command links a local folder; this tool does not write local files or start a run.
        """
        if not dry_run and not confirmed:
            raise ToolError("Show the settings and reasons and ask the user to confirm before creating a project.")
        if not settings["name"].strip() or not (settings["owner"] or "").strip():
            raise ToolError("Choose a project name and owner before creation.")
        remote = require_creation_remote(settings["git_remote_url"])
        if (branch := settings.get("default_branch")) is not None and (
            not re.fullmatch(r"[\w./+-]{1,200}", branch) or branch.startswith(("tag/", "-"))
        ):
            raise ToolError("Give a single default branch, not a ref pattern.")
        if (commit := settings.get("default_commit")) is not None and not re.fullmatch(
            r"[0-9a-fA-F]{40}|[0-9a-fA-F]{64}", commit
        ):
            raise ToolError("Give the full SHA of the pushed default branch HEAD.")
        for field in ("default_environment", "default_store"):
            if settings[field] is not None and not is_uuid(settings[field]):
                raise ToolError(f"{field} must be a Valohai UUID or null to inherit the default.")
        api = get_request_api(server_settings)
        async with remote_locks.setdefault(normalize_git_url(remote), asyncio.Lock()):
            await ensure_remote_absent(api, remote)
            if dry_run:
                return {
                    "next": "confirm",
                    "message": "No changes made. Confirm the settings before creating the project.",
                }
            return await create_linked_project(api, {**settings, "git_remote_url": remote})
