import asyncio
from datetime import UTC, datetime
from typing import NotRequired, TypedDict
from urllib.parse import quote, unquote, urlsplit
from uuid import UUID

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError

from valohai_mcp.api import JSONObject, ValohaiAPI, ValohaiAPIError
from valohai_mcp.auth import get_request_api
from valohai_mcp.settings import Settings

MAX_LISTED_PROJECTS = 20
#: The most recently used projects are picked out of this many, as the API sorts projects without executions first.
MAX_SCANNED_PROJECTS = 100
#: A bare project name is looked for among this many of the user's projects.
MAX_PROJECTS_SEARCHED_BY_NAME = 200
MAX_LISTED_ENVIRONMENTS = 10
#: The project's default environment is picked out of this many, so it's listed even when it sorts late.
MAX_SCANNED_ENVIRONMENTS = 100
MAX_UNFINISHED = 10
MAX_NEWEST_ENDED = 3
MAX_DEFINED_NAMES = 50
MAX_DESCRIPTION_LENGTH = 300

#: The API's status filter values of unfinished and ended work; tasks are never queued.
UNFINISHED_EXECUTION_STATUSES = ["incomplete"]
UNFINISHED_TASK_STATUSES = ["created", "started", "stopping"]
UNFINISHED_PIPELINE_STATUSES = ["created", "queued", "started", "stopping"]
ENDED_STATUSES = ["complete", "error", "stopped"]


class Listing[T](TypedDict):
    shown: int
    total: int
    items: list[T]


class ProjectSummary(TypedDict):
    name: str  # owner/name
    id: str
    url: str
    created: str
    running_executions: int
    queued_executions: int
    last_execution: str | None


class ProjectInfo(TypedDict):
    name: str  # owner/name
    id: str
    url: str
    description: str


class Where(TypedDict):
    host: str
    user: str
    project: NotRequired[ProjectInfo]


class Defines(TypedDict):
    steps: Listing[str]
    tasks: Listing[str]
    pipelines: Listing[str]


class Code(TypedDict):
    commit: str
    ref: str
    adhoc: bool
    repository: str | None
    committed: str | None
    fetched: str
    defines: Defines


class Environment(TypedDict):
    name: str
    slug: str
    has_gpu: bool
    default: bool


class Work(TypedDict):
    reference: str  # #41 for an execution, !4 for a task, =1 for a pipeline
    id: str
    title: str
    step: NotRequired[str]  # executions only
    status: str
    creator: str
    age: str
    url: str


class NewestEnded(TypedDict):
    executions: Listing[Work]
    tasks: Listing[Work]
    pipelines: Listing[Work]


class Activity(TypedDict):
    executions_by_status: dict[str, int]
    unfinished: Listing[Work]
    newest_ended: NewestEnded


class Context(TypedDict):
    as_of: str
    where: Where
    projects: NotRequired[Listing[ProjectSummary]]
    code: NotRequired[Code | None]
    environments: NotRequired[Listing[Environment]]
    activity: NotRequired[Activity]


def now() -> datetime:
    return datetime.now(UTC)


def last_execution_time(project: JSONObject) -> datetime:
    # the API leaves out last_execution_ctime for a project without executions; those sort last
    ctime = project.get("last_execution_ctime")
    return datetime.fromisoformat(ctime) if ctime else datetime.min.replace(tzinfo=UTC)


def format_age(since: str, as_of: datetime) -> str:
    minutes = int((as_of - datetime.fromisoformat(since)).total_seconds() // 60)
    if minutes < 1:
        return "<1 min"
    if minutes < 60:
        return f"{minutes} min"
    if minutes < 24 * 60:
        return f"{minutes // 60} h"
    return f"{minutes // (24 * 60)} d"


def bounded(text: str, limit: int) -> str:
    return text if len(text) <= limit else f"{text[:limit]} [...]"


def summarize_execution(execution: JSONObject, as_of: datetime) -> Work:
    return {
        "reference": f"#{execution['counter']}",
        "id": execution["id"],
        "title": execution["title"],
        "step": execution["step"],
        "status": execution["status"],
        "creator": execution["creator_name"],
        "age": format_age(execution["ctime"], as_of),
        "url": execution["urls"]["display"],
    }


def summarize_task(task: JSONObject, as_of: datetime) -> Work:
    return {
        "reference": f"!{task['counter']}",
        "id": task["id"],
        "title": task["title"],
        "status": task["status"],
        "creator": task["creator_name"],
        "age": format_age(task["ctime"], as_of),
        "url": task["urls"]["display"],
    }


def summarize_pipeline(pipeline: JSONObject, as_of: datetime) -> Work:
    return {
        "reference": f"={pipeline['counter']}",
        "id": pipeline["id"],
        "title": pipeline["title"],
        "status": pipeline["status"],
        "creator": pipeline["creator"]["username"],
        "age": format_age(pipeline["ctime"], as_of),
        "url": pipeline["urls"]["display"],
    }


def project_name(project: JSONObject) -> str:
    return f"{project['owner']['username']}/{project['name']}"


def summarize_project(project: JSONObject) -> ProjectSummary:
    return {
        "name": project_name(project),
        "id": project["id"],
        "url": project["urls"]["display"],
        "created": project["ctime"],
        "running_executions": project["running_execution_count"],
        "queued_executions": project["queued_execution_count"],
        # the API leaves the field out for a project without executions
        "last_execution": project.get("last_execution_ctime"),
    }


def summarize_code(commit: JSONObject, repositories: list[JSONObject]) -> Code:
    names: dict[str, list[str]] = {"step": [], "task": [], "pipeline": []}
    for definition in commit["config"]:
        for kind, names_of_kind in names.items():
            if kind in definition:
                names_of_kind.append(definition[kind]["name"])
    repository_urls = {r["id"]: r["url"] for r in repositories}
    return {
        "commit": commit["identifier"],
        "ref": commit["ref"],
        "adhoc": commit["adhoc"],
        # None for a repository the project no longer has, or one without a URL (only ad hoc commits)
        "repository": repository_urls.get(commit["repository"]) or None,
        "committed": commit["commit_time"],  # None when the version control system gave no time
        "fetched": commit["ctime"],
        "defines": {
            "steps": listing(names["step"][:MAX_DEFINED_NAMES], len(names["step"])),
            "tasks": listing(names["task"][:MAX_DEFINED_NAMES], len(names["task"])),
            "pipelines": listing(names["pipeline"][:MAX_DEFINED_NAMES], len(names["pipeline"])),
        },
    }


def summarize_environments(page: JSONObject) -> Listing[Environment]:
    environments = sorted(page["results"], key=lambda e: not e["is_default"])[:MAX_LISTED_ENVIRONMENTS]
    return {
        "shown": len(environments),
        "total": page["count"],
        "items": [
            {"name": e["name"], "slug": e["slug"], "has_gpu": e["has_gpu"], "default": e["is_default"]}
            for e in environments
        ],
    }


def project_name_or_id(reference: str) -> str:
    """The project ID, owner/name or name in a reference; a URL (…/p/<owner>/<name>/…) gives its owner/name."""
    # owner/name has two parts, so acme/p/ is one even though it contains /p/
    if "/p/" in reference and reference.strip("/").count("/") != 1:
        # only the first /p/: a project can be named p
        parts = urlsplit(reference).path.split("/p/", 1)[1].split("/")
        if len(parts) < 2 or not parts[0] or not parts[1]:
            raise ToolError(f"{reference!r} isn't a project URL; a project URL has …/p/<owner>/<name>/.")
        return f"{unquote(parts[0])}/{unquote(parts[1])}"
    return reference.strip("/")


def is_uuid(value: str) -> bool:
    try:
        UUID(value)
    except ValueError:
        return False
    return True


async def find_project_by_name(api: ValohaiAPI, name: str) -> JSONObject:
    """The user's project whose owner/name or name is `name`, looked for among their projects."""
    page = await api.get("projects/", {"limit": MAX_PROJECTS_SEARCHED_BY_NAME, "no_count": 1})
    truncated = page["next"] is not None
    if truncated and "/" not in name:
        # a project with the same name can be past the searched ones, so a match isn't known to be the only one
        raise ToolError(
            f"You have more than {MAX_PROJECTS_SEARCHED_BY_NAME} projects, too many to find {name!r} by name alone. "
            "Give the project's owner/name, ID or URL."
        )
    matches = [p for p in page["results"] if name in {p["name"], project_name(p)}]
    if not matches:
        searched = f" among your first {MAX_PROJECTS_SEARCHED_BY_NAME} projects" if truncated else ""
        raise ToolError(
            f"You have no project {name!r}{searched}. Give its ID, owner/name or URL, or call get_context without a "
            "project to list your projects."
        )
    if len(matches) > 1:
        names = ", ".join(project_name(p) for p in matches)
        raise ToolError(f"More than one project is named {name!r}: {names}. Give one as owner/name.")
    return await api.get(f"projects/{matches[0]['id']}/")


async def fetch_project(api: ValohaiAPI, reference: str) -> JSONObject:
    name_or_id = project_name_or_id(reference)
    if "/" not in name_or_id and not is_uuid(name_or_id):
        return await find_project_by_name(api, name_or_id)
    try:
        return await api.get(f"projects/{quote(name_or_id)}/")
    except ValohaiAPIError as e:
        if e.status_code != 404:
            raise
    if is_uuid(name_or_id):
        raise ToolError(
            f"You have no project {reference!r}. Give its ID, owner/name or URL, or call get_context without a "
            "project to list your projects."
        )
    # The API finds owner/name only when both are letters, digits and hyphens.
    return await find_project_by_name(api, name_or_id)


async def fetch_work(api: ValohaiAPI, path: str, project_id: str, statuses: list[str], limit: int) -> JSONObject:
    return await api.get(path, {"project": project_id, "status": statuses, "ordering": "-ctime", "limit": limit})


async def fetch_newest_commit(api: ValohaiAPI, project_id: str) -> JSONObject | None:
    """The project's newest commit, with its config, which only the detail endpoint gives."""
    commits = await api.get(
        "commits/", {"project": project_id, "hidden": "false", "ordering": "-commit_time", "limit": 1}
    )
    if not commits["results"]:
        return None  # the project hasn't been fetched
    # an identifier can be in several projects; `project` picks this project's commit
    identifier = commits["results"][0]["identifier"]
    return await api.get(f"commits/{identifier}/", {"project": project_id, "include": "config"})


def listing[T](items: list[T], total: int) -> Listing[T]:
    return {"shown": len(items), "total": total, "items": items}


async def fetch_account_context(api: ValohaiAPI, settings: Settings, as_of: datetime) -> Context:
    me, projects = await asyncio.gather(
        api.get("users/me/"),
        api.get(
            "projects/",
            {
                "include": "running_execution_count,queued_execution_count,last_execution_ctime",
                "ordering": "-last_execution_ctime",
                "limit": MAX_SCANNED_PROJECTS,
            },
        ),
    )
    most_recent = sorted(projects["results"], key=last_execution_time, reverse=True)
    return {
        "as_of": as_of.isoformat(),
        "where": {"host": settings.valohai_url, "user": me["username"]},
        "projects": listing([summarize_project(p) for p in most_recent[:MAX_LISTED_PROJECTS]], projects["count"]),
    }


async def fetch_project_context(api: ValohaiAPI, settings: Settings, reference: str, as_of: datetime) -> Context:
    me, project = await asyncio.gather(api.get("users/me/"), fetch_project(api, reference))
    project_id = project["id"]
    (
        newest_commit,
        environments,
        unfinished_executions,
        unfinished_tasks,
        unfinished_pipelines,
        ended_executions,
        ended_tasks,
        ended_pipelines,
    ) = await asyncio.gather(
        fetch_newest_commit(api, project_id),
        api.get(
            "environments/",
            {"project": project_id, "enabled": "true", "include": "is_default", "limit": MAX_SCANNED_ENVIRONMENTS},
        ),
        fetch_work(api, "executions/", project_id, UNFINISHED_EXECUTION_STATUSES, MAX_UNFINISHED),
        fetch_work(api, "tasks/", project_id, UNFINISHED_TASK_STATUSES, MAX_UNFINISHED),
        fetch_work(api, "pipelines/", project_id, UNFINISHED_PIPELINE_STATUSES, MAX_UNFINISHED),
        fetch_work(api, "executions/", project_id, ENDED_STATUSES, MAX_NEWEST_ENDED),
        fetch_work(api, "tasks/", project_id, ENDED_STATUSES, MAX_NEWEST_ENDED),
        fetch_work(api, "pipelines/", project_id, ENDED_STATUSES, MAX_NEWEST_ENDED),
    )
    unfinished = sorted(
        [
            *((e["ctime"], summarize_execution(e, as_of)) for e in unfinished_executions["results"]),
            *((t["ctime"], summarize_task(t, as_of)) for t in unfinished_tasks["results"]),
            *((p["ctime"], summarize_pipeline(p, as_of)) for p in unfinished_pipelines["results"]),
        ],
        key=lambda created_and_work: datetime.fromisoformat(created_and_work[0]),
        reverse=True,
    )[:MAX_UNFINISHED]
    summary = project["execution_summary"]
    return {
        "as_of": as_of.isoformat(),
        "where": {
            "host": settings.valohai_url,
            "user": me["username"],
            "project": {
                "name": project_name(project),
                "id": project_id,
                "url": project["urls"]["display"],
                "description": bounded(project["description"], MAX_DESCRIPTION_LENGTH),
            },
        },
        "code": summarize_code(newest_commit, project["repositories"]) if newest_commit is not None else None,
        "environments": summarize_environments(environments),
        "activity": {
            "executions_by_status": {
                "total": summary["count"],
                **{k.removesuffix("_count"): v for k, v in summary.items() if k != "count" and v},
            },
            "unfinished": listing(
                [work for _, work in unfinished],
                unfinished_executions["count"] + unfinished_tasks["count"] + unfinished_pipelines["count"],
            ),
            "newest_ended": {
                "executions": listing(
                    [summarize_execution(e, as_of) for e in ended_executions["results"]], ended_executions["count"]
                ),
                "tasks": listing([summarize_task(t, as_of) for t in ended_tasks["results"]], ended_tasks["count"]),
                "pipelines": listing(
                    [summarize_pipeline(p, as_of) for p in ended_pipelines["results"]], ended_pipelines["count"]
                ),
            },
        },
    }


def register(mcp: FastMCP, *, settings: Settings) -> None:
    @mcp.tool
    async def get_context(project: str | None = None) -> Context:
        """
        Find out where you are in Valohai and what is going on. Call this first when you don't yet know the user's
        projects, when a request names a project, or when it is vague ("what's going on?").

        Without a project: the Valohai host, the user, and their projects with their creation times and running and
        queued execution counts. Projects are ordered by their last execution, newest first, then projects that
        never ran; not by creation time.

        With a project: the project; its newest commit and the steps, tasks and pipelines its valohai.yaml defines;
        the environments it can run in, default first; execution counts by status; its unfinished executions,
        tasks and pipelines; and the newest ended ones. References are #<counter> for executions, !<counter> for
        tasks and =<counter> for pipelines; ages are measured from as_of.

        For more about executions, pass IDs from here to list_executions and get_execution_failure_details.
        Follow a pipeline with get_pipeline_status. For a finished pipeline, use get_pipeline_report.

        Args:
            project: The project's ID, owner/name, URL, or name.
        """
        api = get_request_api(settings)
        as_of = now()
        if project is None:
            return await fetch_account_context(api, settings, as_of)
        return await fetch_project_context(api, settings, project, as_of)
