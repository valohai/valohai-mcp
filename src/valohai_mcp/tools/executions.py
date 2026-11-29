import asyncio
from typing import Literal, TypedDict
from urllib.parse import urlsplit
from uuid import UUID

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError

from valohai_mcp.api import JSONObject, JSONValue, QueryParams, ValohaiAPI
from valohai_mcp.auth import get_request_api
from valohai_mcp.settings import Settings

LOG_TAIL_LINES = 150
STATUS_LOG_LINES = 100
MAX_LOG_LINE_LENGTH = 500
MAX_LISTED_EXECUTIONS = 50

# the API's status filter values; "incomplete" covers created, queued, started and stopping
ExecutionStatus = Literal["created", "queued", "started", "stopping", "stopped", "error", "complete", "incomplete"]


class ExecutionSummary(TypedDict):
    id: str
    counter: int
    title: str
    step: str
    status: str
    status_detail: str | None
    project: str  # The project's name, or its ID where the API gives no name
    creator: str
    created: str
    ended: str | None
    duration_seconds: float | None
    web_url: str


class ExecutionFilters(TypedDict, total=False):
    """Query parameters of the executions endpoint that narrow the list; None means unset."""

    project: str | None
    status: ExecutionStatus | None
    step: str | None


class WhatRan(TypedDict):
    commit: str | None
    commit_description: str | None
    image: str
    environment: str
    environment_has_gpu: bool
    command: str
    parameters: JSONValue
    inputs: JSONValue


class LogTail(TypedDict):
    note: str
    lines: list[str]


class FailureDetails(TypedDict):
    execution: ExecutionSummary
    what_ran: WhatRan
    alerts: JSONValue
    status_log: list[str]
    log_tail: LogTail


def summarize_execution(execution: JSONObject) -> ExecutionSummary:
    project = execution["project"]
    return {
        "id": execution["id"],
        "counter": execution["counter"],
        "title": execution["title"],
        "step": execution["step"],
        "status": execution["status"],
        "status_detail": execution["status_detail"],
        # The list endpoint gives the project's ID, the detail endpoint the whole project.
        "project": project["name"] if isinstance(project, dict) else project,
        "creator": execution["creator_name"],
        "created": execution["ctime"],
        "ended": execution["end_time"],
        "duration_seconds": execution["duration"],
        "web_url": execution["urls"]["display"],
    }


def format_log_line(event: JSONObject) -> str:
    message = event["message"]
    if len(message) > MAX_LOG_LINE_LENGTH:
        message = f"{message[:MAX_LOG_LINE_LENGTH]} [...]"
    return f"{event['time']} [{event['stream']}] {message}"


async def fetch_executions(
    api: ValohaiAPI,
    *,
    only_mine: bool,
    filters: ExecutionFilters,
    limit: int,
) -> list[ExecutionSummary]:
    params: QueryParams = {
        "ordering": "-ctime",
        "limit": min(max(limit, 1), MAX_LISTED_EXECUTIONS),
        "no_count": 1,
    }
    if only_mine:
        me = await api.get("users/me/")
        params["creator"] = me["id"]
    if (project := filters.get("project")) is not None:
        params["project"] = project
    if (status := filters.get("status")) is not None:
        params["status"] = status
    if (step := filters.get("step")) is not None:
        params["step"] = step
    body = await api.get("executions/", params)
    return [summarize_execution(e) for e in body["results"]]


def execution_id_from_reference(reference: str) -> str:
    """The execution ID in an execution's ID or URL (…/execution/<id>/)."""
    if "/execution/" in reference:
        # the path only: the web app's tabs are URL fragments (#log)
        return urlsplit(reference).path.split("/execution/")[1].strip("/")
    try:
        UUID(reference)
    except ValueError:
        raise ToolError(
            f"{reference!r} doesn't refer to an execution. Give the execution's ID, its URL, or its counter "
            "(#57) with project_id."
        ) from None
    return reference


def counter_from_reference(reference: str) -> int | None:
    """The counter in a counter reference (#57 or 57); None for any other reference."""
    counter = reference.removeprefix("#")
    return int(counter) if counter.isdigit() else None


def api_execution_id(reference: str, project_id: str | None) -> str:
    """How the API addresses the execution that an ID, URL or counter (#57 or 57, in project_id) refers to.

    The API takes <project ID>:<counter> wherever it takes an execution's ID.
    """
    counter = counter_from_reference(reference)
    if counter is None:
        return execution_id_from_reference(reference)
    if project_id is None:
        raise ToolError(
            f"Execution {reference} is a counter, and counters are numbered per project: pass the project's ID as "
            "project_id, or give the execution's ID or URL instead."
        )
    return f"{project_id}:{counter}"


async def fetch_failure_details(api: ValohaiAPI, execution_id: str) -> FailureDetails:
    detail, status_events, alerts, events = await asyncio.gather(
        api.get(f"executions/{execution_id}/"),
        api.get(f"executions/{execution_id}/status-events/", {"limit": STATUS_LOG_LINES}),
        api.get(f"executions/{execution_id}/alerts/"),
        api.get(f"executions/{execution_id}/events/", {"limit": LOG_TAIL_LINES}),
    )
    commit = detail["commit"]
    environment = detail["environment"]
    log_events = events["events"]
    interpolated_command = detail["interpolated_command"]  # None when the parameters can't be interpolated
    return {
        "execution": summarize_execution(detail),
        "what_ran": {
            "commit": commit["identifier"] if commit is not None else None,
            "commit_description": commit["description"] if commit is not None else None,
            "image": detail["image"],
            "environment": environment["name"],
            "environment_has_gpu": environment["has_gpu"],
            "command": interpolated_command if interpolated_command is not None else detail["command"],
            "parameters": detail["parameters"],
            "inputs": detail["inputs"],
        },
        "alerts": alerts,
        "status_log": [format_log_line(e) for e in status_events["status_events"]],
        "log_tail": {
            "note": (
                f"Last {len(log_events)} of about {events['total']} log lines."
                if events["truncated"]
                else "Complete log."
            ),
            "lines": [format_log_line(e) for e in log_events],
        },
    }


def register(mcp: FastMCP, *, settings: Settings) -> None:
    @mcp.tool
    async def list_executions(
        only_mine: bool = True,
        project_id: str | None = None,
        status: ExecutionStatus | None = None,
        step: str | None = None,
        limit: int = 10,
    ) -> list[ExecutionSummary]:
        """
        List the most recent executions, newest first. By default only the current user's executions, in any
        status and in any project they can access.

        Args:
            only_mine: Only executions the current user created.
            project_id: A project's ID (UUID); only executions in that project.
            status: Only executions in this status. "error" means failed; "incomplete" means not finished
                (created, queued, started or stopping).
            step: Only executions whose step name starts with this (case-sensitive); * is a wildcard, as in *eval*.
            limit: How many executions to return, at most 50.
        """
        api = get_request_api(settings)
        return await fetch_executions(
            api,
            only_mine=only_mine,
            filters={"project": project_id, "status": status, "step": step},
            limit=limit,
        )

    @mcp.tool
    async def get_execution_failure_details(
        execution: str | None = None,
        project_id: str | None = None,
    ) -> FailureDetails:
        """
        Collect what is needed to explain why an execution failed: what was run (step, command, image,
        environment, parameters, inputs), the platform status log (setup, container exit code), alerts,
        and the end of the stdout/stderr log.

        Args:
            execution: The execution's ID, URL or counter (#57 or 57). Without it, the current user's latest
                failed execution.
            project_id: The ID (UUID) of the project that a counter is in.
        """
        api = get_request_api(settings)
        if execution is None:
            latest = await fetch_executions(api, only_mine=True, filters={"status": "error"}, limit=1)
            if not latest:
                raise ToolError("You have no failed executions.")
            execution = latest[0]["id"]
        return await fetch_failure_details(api, api_execution_id(execution, project_id))
