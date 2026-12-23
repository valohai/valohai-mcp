import asyncio
from typing import TypedDict
from urllib.parse import urlsplit

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError

from valohai_mcp.api import JSONObject, JSONValue, QueryParams, ValohaiAPI
from valohai_mcp.auth import get_request_api
from valohai_mcp.settings import Settings
from valohai_mcp.tools.context import bounded, fetch_project, project_name

#: At most this many repositories are compared to a remote URL: those the API's `url` filter returns, or any the user
#: can access on Valohai versions without the filter.
MAX_SCANNED_REPOSITORIES = 500
#: A project name is looked for among this many of the user's projects.
MAX_SCANNED_PROJECTS = 500
MAX_MATCHES = 20
MAX_STEPS = 50
MAX_STEP_PARAMETERS = 100
MAX_STEP_INPUTS = 50
MAX_CHOICES = 20
MAX_STEP_DESCRIPTION_LENGTH = 200
#: The project's default environment is picked out of this many, so it's listed even when it sorts late.
MAX_SCANNED_ENVIRONMENTS = 200
MAX_LISTED_ENVIRONMENTS = 50
MAX_ENVIRONMENT_DESCRIPTION_LENGTH = 200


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
    page = await api.get("repositories/", {"url": git_remote_url, "limit": MAX_SCANNED_REPOSITORIES})
    matches: dict[str, ProjectMatch] = {}
    for repository in page["results"]:
        # Valohai versions without the `url` filter return other repositories too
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
        if truncated:
            action = "The search was incomplete; ask the user to identify the project. Do not create one."
        elif git_remote_url is not None and name is None:
            action = (
                "For a pushed remote, read its default branch and HEAD with `git ls-remote --symref origin HEAD` "
                "and call suggest_project_settings. Stop if there is no pushed HEAD."
            )
        else:
            action = "Search by the remote alone before proposing a new project."
        raise ToolError(
            f"PROJECT_NOT_FOUND: no Valohai project you can access matches {' and '.join(criteria)}{searched}. {action}"
        )
    matches.sort(key=lambda m: m["name"])
    return {"matches": matches[:MAX_MATCHES], "total": len(matches), "search_truncated": truncated}


class CommitInfo(TypedDict):
    identifier: str
    ref: str  # the branch or tag it was fetched from
    committed: str | None  # None when the version control system gave no time
    fetched: str


class StepParameter(TypedDict):
    name: str
    type: str  # string, integer, float or flag
    default: JSONValue  # None when there is none; a list for a parameter that takes multiple values
    optional: bool
    multiple: bool
    choices: list[JSONValue] | None
    description: str | None


class StepInput(TypedDict):
    name: str
    default: JSONValue  # None when there is none; a URL, datum URL or a list of them
    optional: bool
    description: str | None


class Step(TypedDict):
    name: str
    image: str
    environment: str | None  # the environment valohai.yaml sets for the step; None means the project default
    parameters: list[StepParameter]
    parameters_omitted: int
    inputs: list[StepInput]
    inputs_omitted: int


class Steps(TypedDict):
    project: str  # owner/name
    commit: CommitInfo
    steps: list[Step]
    steps_omitted: int


def commit_not_found(what: str, fetched: str | None) -> ToolError:
    if fetched is None:
        why = (
            "Either it hasn't been pushed, or it was pushed after Valohai last fetched the repository; "
            "start_execution fetches the repository before it looks for the commit."
        )
    else:
        why = f"{fetched} If it was pushed, Valohai should know it now, so it likely hasn't been."
    return ToolError(
        f"COMMIT_NOT_FOUND: Valohai has no {what} in this project. {why} Check for unpushed changes (`git status`, "
        "`git log @{u}..`) and ask the user to push them."
    )


async def find_commit(
    api: ValohaiAPI, project_id: str, commit: str | None, branch: str | None, *, fetched: str | None = None
) -> JSONObject:
    """
    The fetched commit with its config: `commit` (an identifier or a prefix of one), the newest commit on `branch`,
    or the project's newest commit fetched from Git. `fetched` says what fetching the repository just did, if it was
    fetched.
    """
    if commit is not None and branch is not None:
        raise ToolError("Give commit or branch, not both.")
    if commit is not None:
        commits = await api.get("commits/", {"project": project_id, "identifier_prefix": commit, "limit": 2})
        if len(commits["results"]) > 1:
            raise ToolError(f"More than one commit starts with {commit!r}. Give more of the commit hash.")
        what = f"commit {commit!r}"
    else:
        newest: QueryParams = {"project": project_id, "ordering": "-commit_time", "limit": 1}
        if branch is not None:
            commits = await api.get("commits/", {**newest, "commit_ref": branch})
            what = f"branch {branch!r}"
        else:
            # A repository's ref is a list of branch patterns, such as "master, main", so it names no one branch.
            # Ad hoc commits are code uploaded from someone's machine, not the repository's.
            commits = await api.get("commits/", {**newest, "adhoc": "false", "hidden": "false"})
            what = "commit fetched from Git"
    if not commits["results"]:
        raise commit_not_found(what, fetched)
    # an identifier can be in several projects; `project` picks this project's commit
    identifier = commits["results"][0]["identifier"]
    return await api.get(f"commits/{identifier}/", {"project": project_id, "include": "config"})


def describe(item: JSONObject) -> str | None:
    description = item.get("description")  # valohai.yaml leaves it out when there is none
    return bounded(description, MAX_STEP_DESCRIPTION_LENGTH) if description else None


def summarize_parameter(parameter: JSONObject) -> StepParameter:
    choices = parameter.get("choices")  # left out when the parameter takes any value
    return {
        "name": parameter["name"],
        "type": parameter["type"],
        # valohai.yaml leaves default out when there is none, and optional out for flags, which always are
        "default": parameter.get("default"),
        "optional": parameter.get("optional", True),
        "multiple": "multiple" in parameter,
        "choices": choices[:MAX_CHOICES] if choices else None,
        "description": describe(parameter),
    }


def summarize_input(input_: JSONObject) -> StepInput:
    return {
        "name": input_["name"],
        "default": input_.get("default"),  # left out when there is none
        "optional": input_["optional"],
        "description": describe(input_),
    }


def summarize_step(step: JSONObject) -> Step:
    # valohai.yaml leaves out what a step doesn't define
    parameters = step.get("parameters", [])
    inputs = step.get("inputs", [])
    return {
        "name": step["name"],
        "image": step["image"],
        "environment": step.get("environment"),
        "parameters": [summarize_parameter(p) for p in parameters[:MAX_STEP_PARAMETERS]],
        "parameters_omitted": max(len(parameters) - MAX_STEP_PARAMETERS, 0),
        "inputs": [summarize_input(i) for i in inputs[:MAX_STEP_INPUTS]],
        "inputs_omitted": max(len(inputs) - MAX_STEP_INPUTS, 0),
    }


def summarize_commit(commit: JSONObject) -> CommitInfo:
    return {
        "identifier": commit["identifier"],
        "ref": commit["ref"],
        "committed": commit["commit_time"],
        "fetched": commit["ctime"],
    }


async def list_project_steps(
    api: ValohaiAPI, project_reference: str, commit: str | None, branch: str | None, step: str | None
) -> Steps:
    project = await fetch_project(api, project_reference)
    commit_detail = await find_commit(api, project["id"], commit, branch)
    steps = [d["step"] for d in commit_detail["config"] if "step" in d]
    if step is not None:
        steps = [s for s in steps if s["name"] == step]
        if not steps:
            raise ToolError(
                f"Commit {commit_detail['identifier']} defines no step {step!r}. Call without step to list them."
            )
    return {
        "project": project_name(project),
        "commit": summarize_commit(commit_detail),
        "steps": [summarize_step(s) for s in steps[:MAX_STEPS]],
        "steps_omitted": max(len(steps) - MAX_STEPS, 0),
    }


class EnvironmentInfo(TypedDict):
    slug: str  # what start_execution takes
    name: str
    default: bool  # the project's default, used when neither the request nor valohai.yaml names one
    type: str  # vm, kubernetes, slurm, …
    gpu: str | None  # free text an admin enters, such as "4x V100"; None for no GPU
    description: str | None  # free text an admin enters, often the CPU and memory, such as "4 cores, 16GB memory"
    spot: bool  # spot instances are cheaper but can be interrupted
    price_per_hour_usd: float
    unfinished_jobs: int  # queued and running jobs; a new run may wait behind them


class Environments(TypedDict):
    project: str  # owner/name
    environments: list[EnvironmentInfo]
    total: int


def summarize_environment(environment: JSONObject) -> EnvironmentInfo:
    return {
        "slug": environment["slug"],
        "name": environment["name"],
        "default": environment["is_default"],
        "type": environment["type"],
        "gpu": environment["gpu_spec"] or None,
        "description": bounded(environment["description"], MAX_ENVIRONMENT_DESCRIPTION_LENGTH) or None,
        "spot": environment["spot"],
        "price_per_hour_usd": float(environment["per_hour_price_usd"]),  # a decimal string, such as "0.42000"
        "unfinished_jobs": environment["unfinished_job_count"],
    }


async def list_project_environments(api: ValohaiAPI, project_reference: str) -> Environments:
    project = await fetch_project(api, project_reference)
    page = await api.get(
        "environments/",
        {
            "project": project["id"],
            "enabled": "true",
            "include": "is_default,unfinished_job_count",
            "limit": MAX_SCANNED_ENVIRONMENTS,
        },
    )
    environments = sorted(page["results"], key=lambda e: not e["is_default"])[:MAX_LISTED_ENVIRONMENTS]
    return {
        "project": project_name(project),
        "environments": [summarize_environment(e) for e in environments],
        "total": page["count"],
    }


def register(mcp: FastMCP, *, settings: Settings) -> None:
    @mcp.tool
    async def find_project(git_remote_url: str | None = None, name: str | None = None) -> ProjectMatches:
        """
        Find the Valohai projects for a Git repository or a project name, among those the user can access.
        Call this first when the user refers to "my project" or "this repository": read the remote with
        `git remote get-url origin` and pass it as git_remote_url. SSH and HTTPS forms of a remote match alike.
        An HTTPS remote can hold credentials (https://user:token@host/…): remove them before passing it.

        Returns every match, each with its owner/name, ID, owner, URL and the matching repository URLs. If there
        is more than one or search_truncated is true, confirm the project with the user. With no match it fails
        with PROJECT_NOT_FOUND; only a complete search by remote alone can lead to project creation.

        Args:
            git_remote_url: The repository's remote URL, such as git@github.com:acme/churn.git.
            name: The project's name or owner/name. With git_remote_url too, only projects matching both.
        """
        return await find_projects(get_request_api(settings), git_remote_url, name)

    @mcp.tool
    async def list_steps(
        project: str,
        commit: str | None = None,
        branch: str | None = None,
        step: str | None = None,
    ) -> Steps:
        """
        List the steps a project's valohai.yaml defines at one commit, with what each takes: its parameters (name,
        type, default, whether optional, choices) and inputs (name, default, whether optional), its image, and the
        environment it asks for. Use it before start_execution, to know which step to run and what it accepts.

        Without commit or branch, uses the project's newest commit fetched from Git, on whichever branch; pass the
        user's current branch (`git branch --show-current`) to get its newest commit instead. Only commits Valohai
        has fetched are known; if the commit or branch isn't, it fails with COMMIT_NOT_FOUND.

        Args:
            project: The project's ID, owner/name, URL, or name.
            commit: A commit hash, or the start of one.
            branch: A branch or tag; its newest fetched commit is used.
            step: Only this step.
        """
        return await list_project_steps(get_request_api(settings), project, commit, branch, step)

    @mcp.tool
    async def list_environments(project: str) -> Environments:
        """
        List the environments (machine types) the user can run a project's executions in, the project's default
        first: each one's slug, name, GPU, description (often CPU and memory), price per hour and queue length.
        Pass a slug as start_execution's environment. When the user asks for a GPU, pick from those with a gpu.

        Args:
            project: The project's ID, owner/name, URL, or name.
        """
        return await list_project_environments(get_request_api(settings), project)
