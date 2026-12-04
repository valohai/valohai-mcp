import asyncio
import logging
from typing import Literal, NotRequired, TypedDict
from uuid import UUID
from weakref import WeakValueDictionary

import httpx
from fastmcp import FastMCP
from fastmcp.exceptions import ToolError

from valohai_mcp.api import JSONObject, ValohaiAPI, ValohaiAPIError
from valohai_mcp.auth import get_request_api
from valohai_mcp.settings import Settings
from valohai_mcp.tools.projects import (
    CreationSettings,
    find_matching_projects,
    normalize_remote,
    project_links,
    validated_branch,
    validated_commit,
    validated_name,
)

logger = logging.getLogger(__name__)

FETCH_WAIT_SECONDS = 20
ConfigStatus = Literal["verified", "missing", "no_steps", "unknown"]
FetchStatus = Literal["not_started", "failed", "pending", "complete", "completed_with_errors", "unknown"]
NextAction = Literal[
    "confirm", "list_steps", "check_repository", "check_settings", "check_configuration", "verify_revision"
]


class CreateProjectResult(TypedDict):
    status: Literal["planned", "created", "created_needs_attention"]
    settings: CreationSettings
    message: str
    next: NextAction
    project_id: NotRequired[str]
    created_name: NotRequired[str]
    display_url: NotRequired[str]
    repository_settings_url: NotRequired[str]
    project_link_command: NotRequired[str]
    fetch_status: NotRequired[FetchStatus]
    config_status: NotRequired[ConfigStatus]
    commit: NotRequired[str]


def _validated(settings: CreationSettings) -> CreationSettings:
    if not settings["git_remote_url"]:
        raise ToolError("Stop: a pushed git remote is required. Do not create a project for a local-only repository.")
    name = validated_name(settings["name"] or "")
    owner = (settings["owner"] or "").strip()
    if not owner:
        raise ToolError("Choose the personal or organization owner before creating a project.")
    remote = settings["git_remote_url"].strip()
    normalize_remote(remote)  # Validate the credential-free remote, but let Valohai convert it on write.
    if len(remote) > 200:  # Public repository create/update schema; fail before creating an unlinked project.
        raise ToolError("The repository URL exceeds the Valohai API limit of 200 characters.")
    settings = {**settings, "name": name, "owner": owner, "git_remote_url": remote}
    if "default_branch" in settings:
        validated_branch(settings["default_branch"])
    if "default_commit" in settings:
        settings["default_commit"] = validated_commit(settings["default_commit"])
    for field in ("default_environment", "default_store"):
        if settings[field] is not None:
            try:
                settings[field] = str(UUID(settings[field]))
            except ValueError:
                raise ToolError(f"{field} must be a Valohai UUID or null to inherit the default.") from None
    return settings


def _failure_detail(error: Exception) -> str:
    if isinstance(error, ValohaiAPIError):
        return error.summary
    logger.warning("Valohai response unavailable (%s)", type(error).__name__)
    return "no confirmed response"


async def _create(api: ValohaiAPI, settings: CreationSettings) -> JSONObject:
    try:
        response = await api.post("projects/", {"name": settings["name"], "owner": settings["owner"]})
        project = response.json()
        project["id"] = str(UUID(str(project["id"])))  # Safe for API paths and the CLI command.
    except ValohaiAPIError as error:
        if error.status_code in {401, 403}:
            raise ToolError(
                f"PROJECT_CREATE_FORBIDDEN: {error.summary}. Use a valid token with 'token' scope and permission for this owner."
            ) from None
        if error.status_code in {400, 409}:
            action = (
                "Choose a different project name for this owner."
                if "unique" in error.codes
                else "Check the name and owner."
            )
            raise ToolError(f"PROJECT_CREATE_REJECTED: {error.summary}. {action}") from None
        detail = error.summary
    except (httpx.RequestError, ValueError, KeyError, TypeError) as error:
        detail = _failure_detail(error)
    else:
        return project
    raise ToolError(f"PROJECT_CREATE_UNKNOWN: {detail}. Check for the project by owner and name; do not retry blindly.")


async def _fetch(api: ValohaiAPI, project: str, repository: int) -> FetchStatus:
    response = await api.post(
        f"projects/{project}/fetch/",
        {"repository": repository, "wait": FETCH_WAIT_SECONDS},
        expected=(200, 201, 202, 409),
    )
    body = response.json()
    if response.status_code in {202, 409}:
        # A 409 points to the fetch already started by repository setup.
        fetch_id = UUID(str(body["id"] if response.status_code == 202 else body["fetch_id"]))
        body = await api.get(f"repository-fetches/{fetch_id}/")
        if body["status"] != "complete":
            return "failed" if body["status"] in {"error", "canceled"} else "pending"
    return "completed_with_errors" if body["errors"] else "complete"


async def _revision(
    api: ValohaiAPI, project: str, repository: int, branch: str, commit: str | None
) -> tuple[str, ConfigStatus] | None:
    if commit is None:
        # Without a client-verified SHA, a ref matching historical commits is ambiguous.
        params = {"project": project, "repository": repository, "adhoc": "false", "commit_ref": branch, "limit": 2}
        commits = (await api.get("commits/", params))["results"]
        if len(commits) != 1:
            return None
        commit = commits[0]["identifier"]
    detail = await api.get(f"commits/{commit}/", {"project": project, "include": "config"})
    if detail["repository"] != repository or branch not in detail["ref_names"]:
        return None
    if not detail["has_config"]:
        return commit, "missing"
    # A config can define only endpoints or pipelines. Do not send its contents to the client.
    if not isinstance(detail["config"], list):
        return None
    steps = (entry.get("step") for entry in detail["config"] if isinstance(entry, dict))
    return commit, "verified" if any(isinstance(step, dict) and step.get("name") for step in steps) else "no_steps"


async def _check_fetch_and_revision(api: ValohaiAPI, repository: int, result: CreateProjectResult) -> None:
    project_id, settings = result["project_id"], result["settings"]
    try:
        status = await _fetch(api, project_id, repository)
    except (ValohaiAPIError, httpx.RequestError, ValueError, KeyError, TypeError) as error:
        rejected = isinstance(error, ValohaiAPIError) and error.method == "POST" and error.status_code == 400
        result["fetch_status"] = "failed" if rejected else "unknown"
        result["message"] = (
            f"Fetch: {_failure_detail(error)}. Check the ref, access and fetch result in repository settings."
        )
        return
    result["fetch_status"] = status
    if status != "complete":
        result["message"] = f"Fetch {status.replace('_', ' ')}. Check repository settings before running."
        return

    result["next"] = "verify_revision"
    branch = settings.get("default_branch")
    if branch is None:
        result["message"] = "Repository fetched. Verify the remote default branch and its head before running."
        return
    try:
        revision = await _revision(api, project_id, repository, branch, settings.get("default_commit"))
    except (ValohaiAPIError, httpx.RequestError, ValueError, KeyError, TypeError) as error:
        result["message"] = (
            f"Repository fetched. Revision verification: {_failure_detail(error)}. Check the selected ref."
        )
        return
    if revision is None:
        result["message"] = "Repository fetched. Verify the selected ref in repository settings."
        return
    result["commit"], config = revision
    result["config_status"] = config
    if config == "verified":
        result["status"], result["next"] = "created", "list_steps"
        result["message"] = f"Configuration found on {branch}."
    else:
        result["next"] = "check_configuration"
        reason = "No usable valohai.yaml" if config == "missing" else "No steps defined"
        result["message"] = f"{reason} on {branch}. Push a step in valohai.yaml and fetch again."


async def _configure_project(api: ValohaiAPI, project: JSONObject, result: CreateProjectResult) -> None:
    project_id, settings = result["project_id"], result["settings"]
    body = {"url": settings["git_remote_url"], "yaml_path": "valohai.yaml"}
    if branch := settings.get("default_branch"):
        body["ref"] = branch
    try:
        if (primary := project["repository"]) is None:  # No primary repository yet.
            repo = await api.post("repositories/", {"project": project_id, **body})
        else:
            repo = await api.patch(f"repositories/{primary['id']}/", body)
        repository = repo.json()["id"]
    except (ValohaiAPIError, httpx.RequestError, ValueError, KeyError, TypeError) as error:
        result["message"] = (
            f"Repository link: {_failure_detail(error)}. Configure remote access in repository settings, "
            "then fetch. Check any approved overrides; do not recreate the project."
        )
        return

    warning = ""
    overrides = {k: settings[k] for k in ("default_store", "default_environment") if settings[k] is not None}
    if overrides:
        try:
            await api.patch(f"project-settings/{project_id}/", overrides)
        except (ValohaiAPIError, httpx.RequestError) as error:
            warning = f" Approved defaults: {_failure_detail(error)}. Check project settings before running."
    await _check_fetch_and_revision(api, repository, result)
    if warning:
        result["message"] += warning
        if result["status"] == "created":
            result["status"], result["next"] = "created_needs_attention", "check_settings"


def _safe_links(api: ValohaiAPI, project: JSONObject) -> tuple[str, str] | None:
    try:
        links = project_links(api, project)
    except KeyError, TypeError, ValueError, AttributeError:
        return None
    return links if all(isinstance(link, str) for link in links) else None


async def _ensure_remote_absent(api: ValohaiAPI, git_remote_url: str) -> None:
    matches = await find_matching_projects(api, git_remote_url=git_remote_url, stop_on_match=True)
    if matches:
        project_id = matches[0]["id"]
        raise ToolError(
            f"PROJECT_REMOTE_EXISTS: this remote already belongs to {project_id}. Use find_project; do not create it again."
        )


def register(mcp: FastMCP, *, settings: Settings) -> None:
    server_settings = settings
    remote_locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()

    @mcp.tool
    async def create_project(
        settings: CreationSettings, dry_run: bool = True, confirmed: bool = False
    ) -> CreateProjectResult:
        """Create a Valohai project for a pushed Git remote. Stop if the remote or pushed HEAD is missing.
        Show the proposed settings and reasons first. An explicitly requested preview (dry_run=true, default)
        validates settings and checks for duplicates, not access or runnable steps; it never creates a project.
        Get explicit approval for creation even after a preview.
        To create, pass the approved settings, confirmed=true and dry_run=false. Requires full token scope
        and the owner's create permission. Returns the project ID, fetch outcome, optional local link command
        and next action. A verified commit is for listing steps, not approval to run them.
        Continue with the returned ID even on partial failure; do not retry creation.
        """
        settings = _validated(settings)
        if not dry_run and not confirmed:
            raise ToolError(
                "PROJECT_CREATION_NOT_CONFIRMED: show the proposed settings and reasons and ask the user first."
            )
        api = get_request_api(server_settings)
        if dry_run:
            await _ensure_remote_absent(api, settings["git_remote_url"])
            return {
                "status": "planned",
                "settings": settings,
                "next": "confirm",
                "message": "Would create the project, link the remote, apply the selected defaults and fetch. No changes made.",
            }
        identity = normalize_remote(settings["git_remote_url"]).identity
        async with remote_locks.setdefault(identity, asyncio.Lock()):
            await _ensure_remote_absent(api, settings["git_remote_url"])
            project = await _create(api, settings)
            result = CreateProjectResult(
                status="created_needs_attention",
                settings=settings,
                message="",
                next="check_repository",
                project_id=project["id"],
                project_link_command=f"vh project link {project['id']}",
                fetch_status="not_started",
                config_status="unknown",
            )
            links = _safe_links(api, project)
            if links is None:
                logger.warning("Project created without usable UI link metadata")
            else:
                result["display_url"], result["repository_settings_url"] = links
            await _configure_project(api, project, result)
            created_name = project.get("name")
            if isinstance(created_name, str) and created_name != settings["name"]:
                result["created_name"] = created_name
            return result
