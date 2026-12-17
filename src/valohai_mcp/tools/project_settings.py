import asyncio
from collections import Counter
from typing import NotRequired, TypedDict
from urllib.parse import urlsplit

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError

from valohai_mcp.api import JSONObject, QueryParams, ValohaiAPI, ValohaiAPIError
from valohai_mcp.auth import get_request_api
from valohai_mcp.settings import Settings
from valohai_mcp.tools.projects import normalize_git_url

#: Proposals infer from this many of the user's newest projects.
RECENT_PROJECT_LIMIT = 10
#: Repositories are looked through per recent project to find one under the remote's namespace.
MAX_REPOSITORIES_PER_PROJECT = 50
MAX_COLLABORATOR_SUGGESTIONS = 10
PROPOSAL_CONCURRENCY = 2


class CreationSettings(TypedDict):
    name: str
    owner: str | None  # None when no eligible owner can be inferred; ask the user
    git_remote_url: str
    default_environment: str | None  # None inherits the owner's default
    default_store: str | None  # None inherits the owner's default
    default_branch: NotRequired[str]
    default_commit: NotRequired[str]


class ProjectProposal(TypedDict):
    settings: CreationSettings
    sources: dict[str, str]
    suggested_users: list[str]
    suggested_teams: list[str]


def require_creation_remote(git_remote_url: str) -> str:
    """
    The stripped remote URL to propose or create from. A remote must be nonempty and credential-free; the caller
    gets the URL Valohai should store, without host-specific rewriting.
    """
    remote = git_remote_url.strip()
    # A Git remote can be a local path. It is not reachable by the hosted server.
    if (
        remote.lower().startswith("file:")
        or not normalize_git_url(remote).partition("/")[0]
        or remote[1:3] in {":/", ":\\"}
    ):
        raise ToolError("A pushed, credential-free Git remote URL is required, not a local path.")
    if "://" in remote:
        parts = urlsplit(remote)
        if parts.query or parts.fragment:
            raise ToolError("The Git remote contains a query or fragment; pass the repository URL without them.")
        if parts.password is not None or (
            parts.scheme.removeprefix("git+") in {"http", "https"} and parts.username is not None
        ):
            raise ToolError("The Git remote contains credentials; pass a credential-free URL.")
    return remote


def _remote_name(remote: str) -> str:
    return remote.rstrip("/").removesuffix(".git").rsplit("/", 1)[-1].rsplit(":", 1)[-1]


def _namespace(url: str) -> str:
    return normalize_git_url(url).rsplit("/", 1)[0]


async def _optional_get(
    api: ValohaiAPI, limit: asyncio.Semaphore, path: str, params: QueryParams | None = None
) -> JSONObject | None:
    try:
        async with limit:
            return await api.get(path, params)
    except ValohaiAPIError as error:
        if error.status_code in {403, 404}:
            return None
        raise


def _unique_mode[T](values: list[T]) -> tuple[T | None, int]:
    top = Counter(values).most_common(2)
    if not top or (len(top) == 2 and top[0][1] == top[1][1]):
        return None, 0
    return top[0]


async def _propose_owner(
    api: ValohaiAPI, projects: list[JSONObject], namespace: str, limit: asyncio.Semaphore
) -> tuple[str | None, str]:
    async with limit:
        options = await api.get("projects/ownership_options/", {"full": 1})
    choices = options["choices"]
    eligible = {choice["name"] for choice in choices if choice["type"] != "team"}
    candidates = [p for p in projects if p["owner"]["username"] in eligible]
    repositories = await asyncio.gather(
        *(
            _optional_get(api, limit, "repositories/", {"project": p["id"], "limit": MAX_REPOSITORIES_PER_PROJECT})
            for p in candidates
        )
    )
    namespace_owners = [
        p["owner"]["username"]
        for p, page in zip(candidates, repositories, strict=True)
        if page is not None and any(_namespace(row["url"]) == namespace for row in page["results"])
    ]
    owners = namespace_owners or [p["owner"]["username"] for p in candidates]
    owner, count = _unique_mode(owners)
    if owner:
        subset = f" with repositories under {namespace}" if namespace_owners else " with an available owner"
        return owner, f"Owns {count} of {len(owners)} sampled projects{subset}."
    organizations = [choice["organization_name"] for choice in choices if choice["type"] == "organization"]
    if not projects and len(organizations) == 1:
        return organizations[0], "No project history; use the available organization and inherit its defaults."
    if len(choices) == 1:
        return choices[0]["name"], "Only available creation owner; inherit its defaults."
    return None, "No unique eligible owner. Ask which available personal, organization or team owner to use."


def _setting(settings: list[JSONObject], key: str, total: int) -> tuple[str | None, str]:
    if not total:
        return None, "No project history; inherit the owner default."
    value, count = _unique_mode([setting[key] for setting in settings])
    # Null inherits the owner default; a custom store also needs a majority, not just a plurality.
    if value is None or (key == "default_store" and count * 2 <= total):
        return (
            None,
            f"Inherit the owner default: no clear custom setting among {len(settings)} readable settings from "
            f"{total} recent projects.",
        )
    return value, f"Used by {count} of {len(settings)} readable settings from {total} recent projects."


async def _collaborators(
    api: ValohaiAPI, projects: list[JSONObject], owner: str | None, limit: asyncio.Semaphore
) -> tuple[list[str], list[str], str]:
    same_owner = [p for p in projects if p["owner"]["username"] == owner]
    if not same_owner:
        return [], [], "No same-owner project history; add collaborators manually."
    responses = await asyncio.gather(
        *(_optional_get(api, limit, f"projects/{p['id']}/collaborators/") for p in same_owner)
    )
    visible = [response for response in responses if response is not None]

    def common(field: str, key: str) -> list[str]:
        counts = Counter(name for response in visible for name in {item[key] for item in response[field]})
        return [name for name, count in counts.most_common() if count * 2 > len(same_owner)][
            :MAX_COLLABORATOR_SUGGESTIONS
        ]

    reason = (
        f"Only users and teams present in a majority of {len(same_owner)} same-owner projects "
        f"({len(visible)} readable). Review and add manually."
    )
    return [name for name in common("collaborators", "username") if name != owner], common("teams", "name"), reason


async def build_project_proposal(
    api: ValohaiAPI,
    git_remote_url: str,
    *,
    name: str | None = None,
    default_branch: str | None = None,
    default_commit: str | None = None,
) -> ProjectProposal:
    remote = require_creation_remote(git_remote_url)
    proposed_name = name.strip() if name is not None else _remote_name(remote)
    if not proposed_name:
        raise ToolError("Choose a project name; none could be derived from the remote URL.")
    settings = CreationSettings(
        name=proposed_name,
        owner=None,
        git_remote_url=remote,
        default_environment=None,
        default_store=None,
    )
    sources = {
        "name": "Provided by caller." if name is not None else "Derived from the repository name.",
        "git_remote_url": "Provided Git remote.",
    }
    if default_branch:
        settings["default_branch"] = default_branch.strip()
        sources["default_branch"] = "Remote default branch reported by the caller."
    if default_commit:
        settings["default_commit"] = default_commit.strip()
        sources["default_commit"] = "Pushed HEAD commit reported by the caller."

    page = await api.get("projects/", {"ordering": "-ctime", "limit": RECENT_PROJECT_LIMIT, "no_count": 1})
    projects = page["results"][:RECENT_PROJECT_LIMIT]
    limit = asyncio.Semaphore(PROPOSAL_CONCURRENCY)
    (settings["owner"], sources["owner"]), *responses = await asyncio.gather(
        _propose_owner(api, projects, _namespace(remote), limit),
        *(_optional_get(api, limit, f"project-settings/{p['id']}/") for p in projects),
    )
    readable = [response for response in responses if response is not None]
    for key in ("default_environment", "default_store"):
        settings[key], sources[key] = _setting(readable, key, len(projects))
    owner = settings["owner"]
    # A majority store seen only in other owners' projects is not evidence for this owner.
    if settings["default_store"] is not None and settings["default_store"] not in {
        response["default_store"]
        for project, response in zip(projects, responses, strict=True)
        if response is not None and project["owner"]["username"] == owner
    }:
        settings["default_store"] = None
        sources["default_store"] = "Inherit the owner default: the majority store was not used by the proposed owner."
    users, teams, sources["collaborators"] = await _collaborators(api, projects, owner, limit)
    return ProjectProposal(
        settings=settings,
        sources=sources,
        suggested_users=users,
        suggested_teams=teams,
    )


def register(mcp: FastMCP, *, settings: Settings) -> None:
    @mcp.tool
    async def suggest_project_settings(
        git_remote_url: str,
        name: str | None = None,
        default_branch: str | None = None,
        default_commit: str | None = None,
    ) -> ProjectProposal:
        """
        Propose settings for creating a Valohai project: name, owner, Git remote, default environment, default
        store, and collaborators to add. Use it after find_project fails with PROJECT_NOT_FOUND for a pushed
        repository. Show the proposed settings and reasons to the user and ask for approval; this makes no changes.

        The proposal infers from the ten newest projects the user can see: an eligible owner, preferring one with
        a repository under the remote's namespace; the environments and stores those projects use; and users and
        teams to add manually. It does not read or copy environment variables.

        Args:
            git_remote_url: The repository's pushed, credential-free remote URL.
            name: The project name; defaults to the repository name.
            default_branch: The remote's default branch, if the caller knows it.
            default_commit: The full SHA at the tip of the remote's default branch, if known.
        """
        return await build_project_proposal(
            get_request_api(settings),
            git_remote_url,
            name=name,
            default_branch=default_branch,
            default_commit=default_commit,
        )
