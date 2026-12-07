import asyncio
from typing import TypedDict
from urllib.parse import urlsplit

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError

from valohai_mcp.api import JSONObject, ValohaiAPI
from valohai_mcp.auth import get_request_api
from valohai_mcp.settings import Settings

#: Repositories are matched to a remote URL among this many of those the user can access.
MAX_SCANNED_REPOSITORIES = 500
#: A project name is looked for among this many of the user's projects.
MAX_SCANNED_PROJECTS = 500
MAX_MATCHES = 20


class ProjectMatch(TypedDict):
    name: str  # owner/name
    id: str
    owner: str
    url: str
    repositories: list[str]  # the URLs of its repositories that match git_remote_url; empty when matched by name


class ProjectMatches(TypedDict):
    matches: list[ProjectMatch]
    total: int
    #: True when the user can access more repositories or projects than were searched
    search_truncated: bool


def normalize_git_url(url: str) -> str:
    """
    A Git remote URL as host/path, lowercased, without user, port, scheme or .git, so that the SSH and HTTPS forms
    of one repository are equal: git@github.com:acme/churn.git and https://github.com/acme/churn give
    github.com/acme/churn.
    """
    url = url.strip()
    if "://" in url:
        parts = urlsplit(url)
        host, path = parts.hostname or "", parts.path
    elif ":" in url:
        # scp-like syntax: [user@]host:path
        host, path = url.split(":", 1)
        host = host.rsplit("@", 1)[-1]
    else:
        host, path = "", url
    path = path.strip("/").removesuffix(".git").strip("/")
    return f"{host}/{path}".lower()


def project_name(project: JSONObject) -> str:
    return f"{project['owner']['username']}/{project['name']}"


def summarize_project(project: JSONObject, repositories: list[str]) -> ProjectMatch:
    return {
        "name": project_name(project),
        "id": project["id"],
        "owner": project["owner"]["username"],
        "url": project["urls"]["display"],
        "repositories": repositories,
    }


async def match_by_remote(api: ValohaiAPI, git_remote_url: str) -> tuple[dict[str, ProjectMatch], bool]:
    """The projects with a repository at `git_remote_url`, by ID, and whether the search was truncated."""
    wanted = normalize_git_url(git_remote_url)
    page = await api.get("repositories/", {"limit": MAX_SCANNED_REPOSITORIES})
    matches: dict[str, ProjectMatch] = {}
    for repository in page["results"]:
        if normalize_git_url(repository["url"]) != wanted:
            continue
        project = repository["project"]
        match = matches.setdefault(project["id"], summarize_project(project, []))
        match["repositories"].append(repository["url"])
    return matches, page["next"] is not None


async def match_by_name(api: ValohaiAPI, name: str) -> tuple[dict[str, ProjectMatch], bool]:
    """The projects whose name or owner/name is `name`, by ID, and whether the search was truncated."""
    page = await api.get("projects/", {"limit": MAX_SCANNED_PROJECTS})
    matches = {p["id"]: summarize_project(p, []) for p in page["results"] if name in {p["name"], project_name(p)}}
    return matches, page["next"] is not None


async def no_matches() -> tuple[dict[str, ProjectMatch], bool]:  # ruff: ignore[unused-async]  # gathered
    return {}, False


async def find_projects(api: ValohaiAPI, git_remote_url: str | None, name: str | None) -> ProjectMatches:
    if git_remote_url is None and name is None:
        raise ToolError("Give git_remote_url, name, or both.")
    (remote_matches, remote_truncated), (name_matches, name_truncated) = await asyncio.gather(
        match_by_remote(api, git_remote_url) if git_remote_url is not None else no_matches(),
        match_by_name(api, name) if name is not None else no_matches(),
    )
    if git_remote_url is not None and name is not None:
        matches = [m for project_id, m in remote_matches.items() if project_id in name_matches]
    else:
        matches = [*remote_matches.values(), *name_matches.values()]
    truncated = remote_truncated or name_truncated
    if not matches:
        criteria = []
        if git_remote_url is not None:
            criteria.append(f"git remote {git_remote_url!r}")
        if name is not None:
            criteria.append(f"name {name!r}")
        searched = " among the repositories and projects searched" if truncated else ""
        raise ToolError(
            f"PROJECT_NOT_FOUND: no Valohai project you can access matches {' and '.join(criteria)}{searched}. "
            "Check the remote with `git remote -v` and ask the user which Valohai project it belongs to; the project "
            "may not exist yet or may not be connected to this repository. These tools can't create projects."
        )
    matches.sort(key=lambda m: m["name"])
    return {"matches": matches[:MAX_MATCHES], "total": len(matches), "search_truncated": truncated}


def register(mcp: FastMCP, *, settings: Settings) -> None:
    @mcp.tool
    async def find_project(git_remote_url: str | None = None, name: str | None = None) -> ProjectMatches:
        """
        Find the Valohai projects for a Git repository or a project name, among those the user can access.
        Call this first when the user refers to "my project" or "this repository": read the remote with
        `git remote get-url origin` and pass it as git_remote_url. SSH and HTTPS forms of a remote match alike.
        An HTTPS remote can hold credentials (https://user:token@host/…): remove them before passing it.

        Returns every match, each with its owner/name, ID, owner, URL and the matching repository URLs. If there
        is more than one, ask the user which project they mean. With no match, it fails with PROJECT_NOT_FOUND.

        Args:
            git_remote_url: The repository's remote URL, such as git@github.com:acme/churn.git.
            name: The project's name or owner/name. With git_remote_url too, only projects matching both.
        """
        return await find_projects(get_request_api(settings), git_remote_url, name)
