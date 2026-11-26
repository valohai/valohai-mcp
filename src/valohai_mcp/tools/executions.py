import asyncio
from typing import TypedDict

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError

from valohai_mcp.api import JSONObject, JSONValue, QueryParams, ValohaiAPI
from valohai_mcp.auth import get_request_api
from valohai_mcp.settings import Settings

LOG_TAIL_LINES = 150
STATUS_LOG_LINES = 100
MAX_LOG_LINE_LENGTH = 500
MAX_LISTED_EXECUTIONS = 50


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


async def fetch_failed_executions(
    api: ValohaiAPI,
    *,
    only_mine: bool,
    project_id: str | None,
    limit: int,
) -> list[ExecutionSummary]:
    params: QueryParams = {
        "status": "error",
        "ordering": "-ctime",
        "limit": min(max(limit, 1), MAX_LISTED_EXECUTIONS),
        "no_count": 1,
    }
    if only_mine:
        me = await api.get("users/me/")
        params["creator"] = me["id"]
    if project_id is not None:
        params["project"] = project_id
    body = await api.get("executions/", params)
    return [summarize_execution(e) for e in body["results"]]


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
    async def list_failed_executions(
        only_mine: bool = True,
        project_id: str | None = None,
        limit: int = 10,
    ) -> list[ExecutionSummary]:
        """
        List the most recent failed (status "error") executions, newest first.
        By default only the current user's executions. Use get_execution_failure_details on one to find out why it failed.
        """
        api = get_request_api(settings)
        return await fetch_failed_executions(api, only_mine=only_mine, project_id=project_id, limit=limit)

    @mcp.tool
    async def get_execution_failure_details(execution_id: str | None = None) -> FailureDetails:
        """
        Collect what is needed to explain why an execution failed: what was run (step, command, image,
        environment, parameters, inputs), the platform status log (setup, container exit code), alerts,
        and the end of the stdout/stderr log.
        Without execution_id, uses the current user's latest failed execution.
        """
        api = get_request_api(settings)
        if execution_id is None:
            latest = await fetch_failed_executions(api, only_mine=True, project_id=None, limit=1)
            if not latest:
                raise ToolError("You have no failed executions.")
            execution_id = latest[0]["id"]
        return await fetch_failure_details(api, execution_id)
