import asyncio
from collections.abc import Collection
from datetime import datetime
from typing import Literal, TypedDict

import httpx
from fastmcp import FastMCP
from fastmcp.exceptions import ToolError

from valohai_mcp.api import JSONObject, JSONValue, ValohaiAPI, ValohaiAPIError
from valohai_mcp.auth import get_request_api
from valohai_mcp.settings import Settings
from valohai_mcp.tools.context import ENDED_STATUSES, fetch_project, project_name
from valohai_mcp.tools.executions import (
    ExecutionFilters,
    Metric,
    WhatRan,
    api_execution_id,
    counter_from_reference,
    describe_resources,
    describe_what_ran,
    fetch_current_user_id,
    fetch_stats,
    format_log_line,
    report_execution_not_found,
    require_latest_execution_id,
    summarize_metrics,
)
from valohai_mcp.tools.projects import MAX_SCANNED_ENVIRONMENTS, CommitInfo, find_commit, summarize_commit

#: How long to wait for Valohai to fetch the repository before starting; tool calls must stay well under 30 s.
FETCH_WAIT_SECONDS = 15
#: How long to wait for the answer to a fetch, over the FETCH_WAIT_SECONDS that Valohai waits for the fetch itself.
FETCH_TIMEOUT_SECONDS = FETCH_WAIT_SECONDS + 5
#: How many valid names an error lists.
MAX_LISTED_NAMES = 30
#: How many of the newest log events are read per call; new lines beyond these since the cursor are lost.
LOG_EVENTS_READ = 1000
MAX_LOG_LINES = 200
DEFAULT_LOG_TAIL = 50
#: Without a cursor, how many of the last log lines get_execution_status returns.
STATUS_LOG_TAIL = 20
MAX_STATUS_METRICS = 50
UNFINISHED_STATUSES = {"created", "queued", "started", "stopping"}
#: How many of the last stderr and status lines a report of a failed execution has.
REPORT_STDERR_LINES = 50
REPORT_STATUS_LINES = 10
MAX_REPORT_OUTPUTS = 100
#: Average GPU use under this, in percent, is reported as under-use.
GPU_UNDERUSE_PERCENT = 10
#: Average CPU or memory use under this, in percent, is reported as under-use.
CPU_UNDERUSE_PERCENT = 10
MEMORY_UNDERUSE_PERCENT = 10

LogStream = Literal["stdout", "stderr", "status", "all"]

type InputURLs = str | list[str]


class ExecutionRequest(TypedDict):
    project: str  # owner/name
    commit: CommitInfo
    step: str
    environment: str  # slug
    parameters: dict[str, JSONValue]  # every parameter sent, defaults included
    inputs: dict[str, list[str]]  # every input sent, defaults included
    title: str | None
    fetch: str  # what fetching the repository did


class StartedExecution(TypedDict):
    id: str
    reference: str  # #<counter>
    status: str
    url: str


class StartResult(TypedDict):
    dry_run: bool
    request: ExecutionRequest
    execution: StartedExecution | None  # None in a dry run


def names(items: list[JSONObject] | dict[str, JSONValue]) -> str:
    listed = [i["name"] for i in items] if isinstance(items, list) else list(items)
    more = f" and {len(listed) - MAX_LISTED_NAMES} more" if len(listed) > MAX_LISTED_NAMES else ""
    return (", ".join(listed[:MAX_LISTED_NAMES]) or "none") + more


def is_number(value: JSONValue) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def to_integer(value: JSONValue) -> int:
    if (isinstance(value, float) and value.is_integer()) or (
        isinstance(value, str) and value.strip().lstrip("+-").isdigit()
    ):
        value = int(value)
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{value!r} isn't an integer")
    return value


def to_float(value: JSONValue) -> float:
    if isinstance(value, str):
        try:
            value = float(value)
        except ValueError:
            raise TypeError(f"{value!r} isn't a number") from None
    if not is_number(value):
        raise TypeError(f"{value!r} isn't a number")
    return float(value)


def to_flag(value: JSONValue) -> bool:
    if isinstance(value, str) and value.lower() in {"true", "false"}:
        value = value.lower() == "true"
    if not isinstance(value, bool):
        raise TypeError(f"{value!r} isn't true or false")
    return value


def to_string(value: JSONValue) -> str:
    if is_number(value):
        value = str(value)
    if not isinstance(value, str):
        raise TypeError(f"{value!r} isn't a string")
    return value


CONVERTERS = {"integer": to_integer, "float": to_float, "flag": to_flag, "string": to_string}


def convert_value(definition: JSONObject, value: JSONValue) -> JSONValue:
    """
    `value` as the type of the parameter `definition`; raises TypeError or ValueError saying what's wrong.
    """
    converted = CONVERTERS[definition["type"]](value)
    # valohai.yaml leaves out the choices and limits a parameter doesn't have
    if (choices := definition.get("choices")) and converted not in choices:
        raise ValueError(f"{converted!r} isn't one of the choices: {', '.join(map(str, choices))}")
    if (minimum := definition.get("min")) is not None and converted < minimum:
        raise ValueError(f"{converted!r} is less than the minimum {minimum}")
    if (maximum := definition.get("max")) is not None and converted > maximum:
        raise ValueError(f"{converted!r} is more than the maximum {maximum}")
    return converted


def resolve_parameters(step: JSONObject, given: dict[str, JSONValue], errors: list[str]) -> dict[str, JSONValue]:
    """
    The parameters to send: `given` converted to their types, and the defaults of the rest. Valohai fills in
    defaults only when a request has no parameters at all, so with any given, the rest must be sent too.
    """
    definitions = {p["name"]: p for p in step.get("parameters", [])}  # left out when the step has none
    resolved: dict[str, JSONValue] = {}
    for name, value in given.items():
        definition = definitions.get(name)
        if definition is None:
            errors.append(f"Unknown parameter {name!r}. The step's parameters are: {names(definitions)}.")
            continue
        try:
            if "multiple" in definition:
                resolved[name] = [convert_value(definition, v) for v in (value if isinstance(value, list) else [value])]
            else:
                resolved[name] = convert_value(definition, value)
        except (TypeError, ValueError) as e:
            errors.append(f"Parameter {name!r} ({definition['type']}): {e}.")
    for name, definition in definitions.items():
        if name in given:
            continue
        default = definition.get("default")  # left out when there is none
        if default is not None:
            resolved[name] = default
        # flags leave out optional; they always are
        elif not definition.get("optional", True):
            errors.append(f"Parameter {name!r} ({definition['type']}) is required and has no default: give a value.")
    return resolved


def resolve_inputs(step: JSONObject, given: dict[str, InputURLs], errors: list[str]) -> dict[str, list[str]]:
    """The inputs to send: `given`, and the defaults of the rest, which Valohai fills in only when none are given."""
    definitions = {i["name"]: i for i in step.get("inputs", [])}  # left out when the step has none
    resolved: dict[str, list[str]] = {}
    for name, urls in given.items():
        if name not in definitions:
            errors.append(f"Unknown input {name!r}. The step's inputs are: {names(definitions)}.")
            continue
        given_urls = [url.strip() for url in ([urls] if isinstance(urls, str) else urls)]
        if not given_urls or not all(given_urls):
            errors.append(f"Input {name!r} has no URL or an empty one: give URLs or datum URLs, or leave it out.")
            continue
        resolved[name] = given_urls
    for name, definition in definitions.items():
        default = definition.get("default")  # left out when there is none
        if name not in given and default:
            resolved[name] = [default] if isinstance(default, str) else default
        if name not in given and not resolved.get(name) and not definition["optional"]:
            errors.append(f"Input {name!r} is required and has no default: give one or more URLs or datum URLs.")
    return resolved


def resolve_environment(step: JSONObject, environments: JSONObject, requested: str | None, errors: list[str]) -> str:
    """The slug of the environment to run in: `requested`, the one valohai.yaml sets, or the project's default."""
    listed = environments["results"]
    # an environment past the page read may still exist, so only a complete list can tell it doesn't
    complete = environments["count"] <= len(listed)
    if requested is not None:
        if complete and requested not in {e["slug"] for e in listed}:
            errors.append(
                f"Unknown environment {requested!r}. Call list_environments for the slugs this project can use."
            )
        return requested
    if step_environment := step.get("environment"):  # left out when valohai.yaml doesn't set one
        if complete and step_environment not in {e["slug"] for e in listed}:
            errors.append(
                f"The step's environment {step_environment!r} in valohai.yaml isn't one this project can use. "
                "Pick one with list_environments and pass it as environment."
            )
        return step_environment
    default = next((e["slug"] for e in listed if e["is_default"]), None)
    if default is None:
        errors.append("The project has no default environment. Pick one with list_environments.")
        return ""
    return default


async def fetch_repository(api: ValohaiAPI, project_id: str, branch: str | None) -> str:
    """
    Fetch the project's repository, `branch` only if given, so that recently pushed commits are known.
    Returns what happened; a fetch that fails or takes too long isn't an error, as the commits fetched before
    may be enough.
    """
    try:
        async with asyncio.timeout(FETCH_TIMEOUT_SECONDS):
            result = await api.post(
                f"projects/{project_id}/fetch/", {"wait": FETCH_WAIT_SECONDS, **({"ref": branch} if branch else {})}
            )
    except TimeoutError:
        return f"Valohai didn't answer the fetch in {FETCH_TIMEOUT_SECONDS} s; using the commits fetched before."
    except httpx.TransportError as e:
        return f"Fetching failed, so using the commits fetched before: {e!r}"
    except ValohaiAPIError as e:
        if e.status_code == 409:
            return "Not fetched: another fetch of the repository is running; using the commits fetched before."
        return f"Fetching failed, so using the commits fetched before: {e}"
    # 202 Accepted: still fetching
    if "commits" not in result:
        return f"Fetching took over {FETCH_WAIT_SECONDS} s and continues; using the commits fetched before."
    return f"Fetched the repository; new commits: {len(result['commits'])}."


async def find_commit_to_run(
    api: ValohaiAPI, project_id: str, commit: str | None, branch: str | None
) -> tuple[JSONObject, str]:
    """The commit to run, with its config, and what fetching the repository did."""
    if commit is not None:
        # a known commit doesn't change, so the repository is fetched only when the commit isn't known yet
        try:
            return await find_commit(api, project_id, commit, None), "Not fetched: the commit was already known."
        except ToolError as e:
            if not str(e).startswith("COMMIT_NOT_FOUND"):
                raise
    fetch = await fetch_repository(api, project_id, branch)
    return await find_commit(api, project_id, commit, branch, fetched=fetch), fetch


class StartArguments(TypedDict):
    project: str
    step: str
    commit: str | None
    branch: str | None
    parameters: dict[str, JSONValue]
    inputs: dict[str, InputURLs]
    environment: str | None
    title: str | None
    dry_run: bool


async def resolve_request(api: ValohaiAPI, arguments: StartArguments) -> tuple[ExecutionRequest, JSONObject]:
    """The request as it will be sent, checked against the step, and the API payload that sends it."""
    commit, branch, step_name = arguments["commit"], arguments["branch"], arguments["step"]
    if commit is not None and branch is not None:
        raise ToolError("Give commit or branch, not both.")
    project = await fetch_project(api, arguments["project"])
    (commit_detail, fetch), environments = await asyncio.gather(
        find_commit_to_run(api, project["id"], commit, branch),
        api.get(
            "environments/",
            {"project": project["id"], "enabled": "true", "include": "is_default", "limit": MAX_SCANNED_ENVIRONMENTS},
        ),
    )
    steps = [d["step"] for d in commit_detail["config"] if "step" in d]
    step = next((s for s in steps if s["name"] == step_name), None)
    if step is None:
        raise ToolError(
            f"Commit {commit_detail['identifier']} has no step {step_name!r}. Its steps are: {names(steps)}."
        )
    errors: list[str] = []
    request: ExecutionRequest = {
        "project": project_name(project),
        "commit": summarize_commit(commit_detail),
        "step": step_name,
        "environment": resolve_environment(step, environments, arguments["environment"], errors),
        "parameters": resolve_parameters(step, arguments["parameters"], errors),
        "inputs": resolve_inputs(step, arguments["inputs"], errors),
        "title": arguments["title"],
        "fetch": fetch,
    }
    if errors:
        raise ToolError(f"Can't run step {step_name!r}:\n- " + "\n- ".join(errors))
    payload: JSONObject = {
        "project": project["id"],
        "commit": commit_detail["identifier"],
        "step": step_name,
        "environment": request["environment"],
        "parameters": request["parameters"],
        "inputs": request["inputs"],
        **({"title": arguments["title"]} if arguments["title"] else {}),
    }
    return request, payload


async def start(api: ValohaiAPI, arguments: StartArguments) -> StartResult:
    request, payload = await resolve_request(api, arguments)
    if arguments["dry_run"]:
        return {"dry_run": True, "request": request, "execution": None}
    execution = await api.post("executions/", payload)
    return {
        "dry_run": False,
        "request": request,
        "execution": {
            "id": execution["id"],
            "reference": f"#{execution['counter']}",
            "status": execution["status"],
            "url": execution["urls"]["display"],
        },
    }


class LogLines(TypedDict):
    lines: list[str]  # oldest first: <time> [<stream>] <message>
    next_cursor: str  # pass as since_cursor to get only the lines after these
    more: bool  # more new lines than one call returns: call again with next_cursor right away
    skipped: bool  # some lines between since_cursor and these were too old to read, so they're missing


class ResourceUsageNow(TypedDict):
    current: float | None  # None when the latest reading has no value
    peak: float
    total: float | None  # None when Valohai doesn't know what the execution has


class UsageNow(TypedDict):
    """An execution's use of each resource now and at its peak, as in Usage; None for a resource with no data."""

    cpu_cores: ResourceUsageNow | None  # busy CPU cores
    memory_mib: ResourceUsageNow | None
    gpus: ResourceUsageNow | None  # busy GPUs; only with one GPU
    gpu_memory_mib: ResourceUsageNow | None


class ExecutionHeader(TypedDict):
    id: str
    reference: str  # #<counter>
    project: str
    step: str
    title: str
    status: str  # created, queued, started, stopping, complete, error or stopped
    status_detail: str | None
    url: str


class ExecutionProgress(TypedDict):
    execution: ExecutionHeader
    finished: bool
    created: str
    ended: str | None
    duration_seconds: float | None  # how long it has run, or ran
    #: the latest value of each metadata key the execution printed
    metrics: dict[str, JSONValue]
    metrics_omitted: int
    usage: UsageNow | None  # None before the execution runs, or when it reported no stats
    log: LogLines


class Outcome(TypedDict):
    status: str  # complete, error or stopped
    status_detail: str | None
    #: for an execution that didn't complete: the last stderr lines, and the last platform status lines (exit code)
    stderr_tail: list[str]
    status_tail: list[str]


class Timing(TypedDict):
    created: str
    ended: str | None
    run_seconds: float | None
    total_seconds: float | None  # from creation to end
    queued_seconds: float | None  # total minus run time: waiting for a machine, and setting it up


class ResourceUsageAverage(TypedDict):
    average: float | None  # None when the readings have no value
    peak: float
    total: float | None  # None when Valohai doesn't know what the execution had


class UsageSummary(TypedDict):
    """An execution's average and peak use of each resource, as in Usage; None for a resource with no data."""

    cpu_cores: ResourceUsageAverage | None  # busy CPU cores
    memory_mib: ResourceUsageAverage | None
    gpus: ResourceUsageAverage | None  # busy GPUs; only with one GPU
    gpu_memory_mib: ResourceUsageAverage | None
    hints: list[str]  # clear under-use, such as a GPU that was mostly idle


class Output(TypedDict):
    name: str
    size_bytes: int
    datum_url: str  # datum://<id>, what an execution's input takes
    url: str  # where it is stored


class ExecutionReport(TypedDict):
    execution: ExecutionHeader
    what_ran: WhatRan
    outcome: Outcome
    timing: Timing
    price_usd: float
    metrics: dict[str, Metric]  # each numeric metric's final, min and max value
    metrics_left_out: int  # metadata keys whose values aren't numbers
    metrics_omitted: int  # numeric metrics past the cap
    usage: UsageSummary | None  # None when the execution reported no stats
    outputs: list[Output]
    outputs_total: int


class StopResult(TypedDict):
    execution: ExecutionHeader
    message: str


class LogCursor(TypedDict):
    time: str  # the time of the last log event read
    seen: int  # how many events at that time were read; events can share a time


async def resolve_execution_id(api: ValohaiAPI, execution: str, project: str | None) -> str:
    """How the API addresses the execution that an ID, URL or counter (#57 or 57, in `project`) refers to."""
    project_id = None
    if counter_from_reference(execution) is not None:
        # api_execution_id's own error names project_id, which the run tools don't have
        if project is None:
            raise ToolError(
                f"Execution {execution} is a counter, and counters are numbered per project: pass the project too, "
                "or give the execution's ID or URL instead."
            )
        project_id = (await fetch_project(api, project))["id"]
    return api_execution_id(execution, project_id, project_argument="project")


async def resolve_latest_execution_id(
    api: ValohaiAPI, project: str | None, *, step: str | None, only_mine: bool, statuses: Collection[str] | None
) -> str:
    """
    How the API addresses the newest execution that matches.

    Args:
        project: The project's ID, owner/name, URL or name; None for any project.
        step: The step's exact name; None for any step.
        only_mine: Whether to count only the current user's executions.
        statuses: The statuses the execution can have; None for any status.
    """
    project_id = (await fetch_project(api, project))["id"] if project is not None else None
    creator = await fetch_current_user_id(api) if only_mine else None
    filters: ExecutionFilters = {"creator": creator, "project": project_id, "step": step}
    return await require_latest_execution_id(api, filters=filters, statuses=statuses)


async def resolve_reference(  # ruff: ignore[too-many-arguments]  # the run tools' arguments, passed on
    api: ValohaiAPI,
    execution: str,
    project: str | None,
    *,
    step: str | None,
    only_mine: bool,
    statuses: Collection[str] | None,
) -> str:
    """
    How the API addresses `execution`: "latest" (the newest execution that matches), or an ID, URL or counter.

    Args:
        execution: The run tool's execution argument.
        project: The project's ID, owner/name, URL or name: needed for a counter, and with "latest", only its
            executions count.
        step: The step's exact name, which "latest" must have; None for any step.
        only_mine: Whether "latest" counts only the current user's executions.
        statuses: The statuses "latest" can have; None for any status.
    """
    if execution == "latest":
        return await resolve_latest_execution_id(api, project, step=step, only_mine=only_mine, statuses=statuses)
    if step is not None:
        raise ToolError(
            f'step works only with execution="latest". Pass "latest" instead of {execution!r}, or leave the step out.'
        )
    return await resolve_execution_id(api, execution, project)


def encode_cursor(cursor: LogCursor) -> str:
    return f"{cursor['time']}|{cursor['seen']}"


def decode_cursor(cursor: str) -> LogCursor:
    time, _, seen = cursor.rpartition("|")
    try:
        datetime.fromisoformat(time)
        return {"time": time, "seen": int(seen)}
    except ValueError:
        raise ToolError(f"{cursor!r} isn't a cursor. Pass a next_cursor from an earlier call as is.") from None


def cursor_after(events: list[JSONObject]) -> LogCursor | None:
    """The cursor after the last of `events`; None if there are none."""
    if not events:
        return None
    time = events[-1]["time"]
    return {"time": time, "seen": sum(1 for e in events if e["time"] == time)}


def events_after(events: list[JSONObject], cursor: LogCursor) -> tuple[list[JSONObject], bool]:
    """
    The events after `cursor`, and whether some events after it may be missing from the start of `events`: unless
    `events` start before the cursor's time, those at its time and after may have been cut off before what was read.
    """
    after = datetime.fromisoformat(cursor["time"])
    new: list[JSONObject] = []
    at_cursor = 0
    for event in events:
        time = datetime.fromisoformat(event["time"])
        if time > after:
            new.append(event)
        elif time == after:
            at_cursor += 1
            if at_cursor > cursor["seen"]:
                new.append(event)
    # counts at the cursor's time can't tell which of its events were read before, so only an earlier one is proof
    reached_cursor = bool(events) and datetime.fromisoformat(events[0]["time"]) < after
    return new, not reached_cursor


async def read_logs(
    api: ValohaiAPI, execution_id: str, stream: LogStream, tail: int, since_cursor: str | None
) -> LogLines:
    body = await api.get(f"executions/{execution_id}/events/", {"limit": LOG_EVENTS_READ})
    events = body["events"]
    if since_cursor:
        cursor = decode_cursor(since_cursor)
        new, skipped = events_after(events, cursor)
        skipped = skipped and body["truncated"]
        # oldest first, so that the next call goes on from where these end
        returned, more = new[:MAX_LOG_LINES], len(new) > MAX_LOG_LINES
        next_cursor = cursor_after(events[: len(events) - len(new) + len(returned)]) or cursor
    else:
        returned, more, skipped = events, False, False
        next_cursor = cursor_after(events) or {"time": datetime.min.isoformat(), "seen": 0}
    lines = [format_log_line(e) for e in returned if stream in {"all", e["stream"]}]
    if not since_cursor:
        lines = lines[-min(max(tail, 1), MAX_LOG_LINES) :]
    return {"lines": lines, "next_cursor": encode_cursor(next_cursor), "more": more, "skipped": skipped}


def summarize_header(detail: JSONObject) -> ExecutionHeader:
    return {
        "id": detail["id"],
        "reference": f"#{detail['counter']}",
        "project": project_name(detail["project"]),
        "step": detail["step"],
        "title": detail["title"],
        "status": detail["status"],
        "status_detail": detail["status_detail"],
        "url": detail["urls"]["display"],
    }


def latest_metrics(detail: JSONObject) -> tuple[dict[str, JSONValue], int]:
    """The latest value of each metadata key, capped, and how many keys the cap left out."""
    metadata = detail["cumulative_metadata"] or {}  # None before the execution prints any metadata
    # _time is when the metadata was printed, not a metric
    metrics = {key: value for key, value in metadata.items() if key != "_time"}
    return dict(list(metrics.items())[:MAX_STATUS_METRICS]), max(len(metrics) - MAX_STATUS_METRICS, 0)


def describe_usage_now(stats: JSONObject | None) -> UsageNow | None:
    """An execution's use of CPU, memory and GPU now and at its peak, from its stats."""
    if stats is None:
        return None
    readings = stats["stats"]
    return describe_resources(readings["version"], {"current": readings["current"], "peak": readings["peak"]})


async def fetch_status(api: ValohaiAPI, execution_id: str, since_cursor: str | None) -> ExecutionProgress:
    detail, stats, log = await asyncio.gather(
        api.get(f"executions/{execution_id}/"),
        fetch_stats(api, execution_id),
        read_logs(api, execution_id, "all", STATUS_LOG_TAIL, since_cursor),
    )
    metrics, metrics_omitted = latest_metrics(detail)
    return {
        "execution": summarize_header(detail),
        "finished": detail["status"] not in UNFINISHED_STATUSES,
        "created": detail["ctime"],
        "ended": detail["end_time"],
        "duration_seconds": detail["duration"],
        "metrics": metrics,
        "metrics_omitted": metrics_omitted,
        "usage": describe_usage_now(stats),
        "log": log,
    }


def average_readings(windows: list[JSONObject]) -> tuple[JSONObject, JSONObject]:
    """
    The average and the maximum of each stat over aggregate stats windows, weighted by their sample counts.
    The machine's size (CPU and GPU counts, total memory) isn't averaged: both give its maximum.
    """
    weights = [w.get("n_entries") or 1 for w in windows]  # left out by older workers
    average: JSONObject = {}
    peak: JSONObject = {}
    for key in windows[0]["avg"]:
        peak[key] = max(w["max"][key] for w in windows if key in w["max"])
        if key.startswith("num_") or key.endswith("_total_kb"):
            average[key] = peak[key]
            continue
        values = [(w["avg"][key], weight) for w, weight in zip(windows, weights, strict=True) if key in w["avg"]]
        average[key] = sum(v * weight for v, weight in values) / sum(weight for _, weight in values)
    return average, peak


def average_percent(resource: ResourceUsageAverage | None) -> float | None:
    """A resource's average use in percent of what the execution had; None when either isn't known."""
    if resource is None or resource["average"] is None or not resource["total"]:
        return None
    return round(resource["average"] / resource["total"] * 100, 1)


def usage_hints(resources: dict[str, ResourceUsageAverage | None], environment_has_gpu: bool) -> list[str]:
    hints = []
    gpu = average_percent(resources["gpus"])
    if environment_has_gpu and gpu is not None and gpu < GPU_UNDERUSE_PERCENT:
        hints.append(
            f"The GPU was used {gpu} % on average: a CPU environment may do, at lower cost, or the code may not use "
            "the GPU."
        )
    cpu = average_percent(resources["cpu_cores"])
    if cpu is not None and cpu < CPU_UNDERUSE_PERCENT:
        hints.append(f"The CPUs were used {cpu} % on average: a smaller machine may do.")
    memory = resources["memory_mib"]
    percent = average_percent(memory)
    if memory is not None and percent is not None and percent < MEMORY_UNDERUSE_PERCENT:
        hints.append(
            f"{memory['average']} MiB of {memory['total']} MiB of memory was used on average: a smaller machine may do."
        )
    return hints


def summarize_usage(aggregate_stats: JSONObject, environment_has_gpu: bool) -> UsageSummary | None:
    # the API answers 204 No Content, read as {}, when the execution has no stats
    windows = aggregate_stats.get("aggregate_stats")
    if not windows:
        return None
    average, peak = average_readings(windows)
    # aggregate stats come only from version 2 workers
    resources = describe_resources(2, {"average": average, "peak": peak})
    return {**resources, "hints": usage_hints(resources, environment_has_gpu)}


def seconds_between(start: str, end: str | None) -> float | None:
    if end is None:
        return None
    return round((datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds(), 1)


def summarize_timing(detail: JSONObject) -> Timing:
    run, total = detail["duration"], seconds_between(detail["ctime"], detail["end_time"])
    return {
        "created": detail["ctime"],
        "ended": detail["end_time"],
        "run_seconds": round(run, 1) if run is not None else None,  # None for one stopped before it ran
        "total_seconds": total,
        "queued_seconds": round(total - run, 1) if total is not None and run is not None else None,
    }


def summarize_outcome(detail: JSONObject, events: list[JSONObject]) -> Outcome:
    failed = detail["status"] != "complete"
    stderr = [format_log_line(e) for e in events if e["stream"] == "stderr"] if failed else []
    status = [format_log_line(e) for e in events if e["stream"] == "status"] if failed else []
    return {
        "status": detail["status"],
        "status_detail": detail["status_detail"],
        "stderr_tail": stderr[-REPORT_STDERR_LINES:],
        "status_tail": status[-REPORT_STATUS_LINES:],
    }


def summarize_output(output: JSONObject) -> Output:
    return {
        "name": output["name"],
        "size_bytes": output["size"],
        "datum_url": f"datum://{output['id']}",
        "url": output["url"],
    }


async def fetch_report(api: ValohaiAPI, execution_id: str) -> ExecutionReport:
    detail = await api.get(f"executions/{execution_id}/")
    if detail["status"] in UNFINISHED_STATUSES:
        raise ToolError(
            f"NOT_FINISHED: Execution #{detail['counter']} is {detail['status']}, so there is no report yet. Follow it "
            "with get_execution_status, and ask for the report once finished is true."
        )
    stream, aggregate_stats, events, outputs = await asyncio.gather(
        api.get(f"executions/{execution_id}/metadata/"),
        api.get(f"executions/{execution_id}/aggregate_stats/"),
        api.get(f"executions/{execution_id}/events/", {"limit": LOG_EVENTS_READ}),
        api.get(f"executions/{execution_id}/outputs/"),
    )
    metrics, metrics_left_out, metrics_omitted = summarize_metrics(detail, stream, None)
    return {
        "execution": summarize_header(detail),
        "what_ran": describe_what_ran(detail),
        "outcome": summarize_outcome(detail, events["events"]),
        "timing": summarize_timing(detail),
        "price_usd": detail["price"],
        "metrics": metrics,
        "metrics_left_out": metrics_left_out,
        "metrics_omitted": metrics_omitted,
        "usage": summarize_usage(aggregate_stats, detail["environment"]["has_gpu"]),
        # the outputs endpoint isn't paginated: it gives a list
        "outputs": [summarize_output(o) for o in outputs[:MAX_REPORT_OUTPUTS]],
        "outputs_total": len(outputs),
    }


async def stop(api: ValohaiAPI, execution_id: str) -> StopResult:
    try:
        response = await api.post(f"executions/{execution_id}/stop/", {})
    except ValohaiAPIError as e:
        if e.status_code != 412:
            raise
        # 412 Precondition Failed: it has ended, or is stopping already
        detail = await api.get(f"executions/{execution_id}/")
        return {
            "execution": summarize_header(detail),
            "message": f"Not stopped: the execution is {detail['status']} already.",
        }
    detail = await api.get(f"executions/{execution_id}/")
    return {"execution": summarize_header(detail), "message": response["message"]}


def register(mcp: FastMCP, *, settings: Settings) -> None:
    @mcp.tool
    # its parameters are the tool's interface
    async def start_execution(  # ruff: ignore[too-many-arguments, too-many-positional-arguments]
        project: str,
        step: str,
        commit: str | None = None,
        branch: str | None = None,
        parameters: dict[str, JSONValue] | None = None,
        inputs: dict[str, InputURLs] | None = None,
        environment: str | None = None,
        title: str | None = None,
        dry_run: bool = False,
    ) -> StartResult:
        """
        Start an execution: run one step of the project's valohai.yaml at a commit Valohai has fetched from Git.
        This changes data and costs money: the execution runs on a machine billed to the project's owner.

        Before starting for real, confirm the project, commit, step, environment and parameters with the user, unless
        they already gave all of them. Call it with dry_run=true first to get those as they will be sent, defaults
        included, and show them to the user. Once they confirm, start it with the dry run's
        request.commit.identifier as commit and request.environment as environment: a branch can get new commits
        in between.

        It fetches the repository first, so commits pushed since the last fetch are found. Local, unpushed code can't
        run: if the commit or branch isn't found, it fails with COMMIT_NOT_FOUND; check for unpushed changes and ask
        the user to push them. Parameters, inputs and the environment are checked against the step before anything
        starts; errors list what is valid. It needs a Valohai token that can make changes (scope `api`).

        Returns at once with the execution's ID, #counter, status and URL; it doesn't wait for the run. Follow it with
        get_execution_status.

        Args:
            project: The project's ID, owner/name, URL, or name.
            step: The step's name, as list_steps gives it.
            commit: A commit hash, or the start of one. Without commit or branch: the project's newest commit.
            branch: A branch or tag; its newest commit is used. Pass the user's current branch to run their code.
            parameters: Parameter values by name, such as {"learning_rate": 0.01}; the rest get their defaults.
            inputs: Input URLs or datum URLs by input name, one or a list; the rest get their defaults.
            environment: The slug of the environment to run in, from list_environments. Default: the one valohai.yaml
                sets for the step, or the project's default.
            title: A title for the execution.
            dry_run: Check the request and return it without starting anything.
        """
        arguments: StartArguments = {
            "project": project,
            "step": step,
            "commit": commit,
            "branch": branch,
            "parameters": parameters or {},
            "inputs": inputs or {},
            "environment": environment,
            "title": title,
            "dry_run": dry_run,
        }
        return await start(get_request_api(settings), arguments)

    @mcp.tool
    async def get_execution_logs(
        execution: str,
        project: str | None = None,
        stream: LogStream = "all",
        tail: int = DEFAULT_LOG_TAIL,
        since_cursor: str | None = None,
    ) -> LogLines:
        """
        Read an execution's log: stdout, stderr and the platform's status messages. Without since_cursor, the last
        `tail` lines. To follow a running execution, call again with since_cursor set to the next_cursor you got:
        you get only the lines after those, never the same line twice. If `more` is true, call again right away.

        Args:
            execution: The execution's ID, URL or counter (#57 or 57, with project).
            project: The project's ID, owner/name, URL or name; needed for a counter.
            stream: Only this stream's lines; "status" is the platform's messages (setup, exit code).
            tail: Without since_cursor, how many of the last lines to return, at most 200.
            since_cursor: A next_cursor from an earlier call on this execution.
        """
        api = get_request_api(settings)
        execution_id = await resolve_execution_id(api, execution, project)
        with report_execution_not_found(execution, project_argument="project"):
            return await read_logs(api, execution_id, stream, tail, since_cursor)

    @mcp.tool
    async def get_execution_status(
        execution: str,
        project: str | None = None,
        since_cursor: str | None = None,
        step: str | None = None,
        only_mine: bool = True,
    ) -> ExecutionProgress:
        """
        Check how an execution is doing: its status, how long it has run, the latest value of each metric it
        printed, its CPU, memory and GPU use now and at peak (busy CPU cores, MiB, busy GPUs; each against what it
        has), and its newest log lines. Returns at once; it doesn't wait for the run.

        To follow a run, call it again every so often (every 30 to 60 s suits most runs) with execution set to the
        execution.id you got and since_cursor set to log.next_cursor: the log then has only the lines after those you
        have seen. If log.more is true, call again right away. When finished is true and log.more is false, the run
        is over and its log read: call get_execution_report for the summary.

        Args:
            execution: The execution's ID, URL or counter (#57 or 57, with project), or "latest": the newest
                execution, in any status.
            project: The project's ID, owner/name, URL or name; needed for a counter. With "latest", only this
                project's executions count.
            since_cursor: The log.next_cursor of an earlier call on this execution.
            step: The step's name, as list_steps gives it. With "latest", only this step's executions count.
            only_mine: Whether "latest" counts only the current user's executions.
        """
        # a cursor doesn't record its execution, so with "latest" it could be applied to a newer run's log
        if execution == "latest" and since_cursor is not None:
            raise ToolError(
                "since_cursor works only with the execution's ID: pass the execution.id the first call returned, "
                'not "latest".'
            )
        api = get_request_api(settings)
        execution_id = await resolve_reference(api, execution, project, step=step, only_mine=only_mine, statuses=None)
        with report_execution_not_found(execution, project_argument="project"):
            return await fetch_status(api, execution_id, since_cursor)

    @mcp.tool
    async def get_execution_report(
        execution: str, project: str | None = None, step: str | None = None, only_mine: bool = True
    ) -> ExecutionReport:
        """
        Summarize a finished execution (complete, error or stopped), to report on it to the user: what ran (commit,
        step, environment, parameters, inputs), the outcome (for a failure, the last stderr and status lines),
        timing (queued, run and total time), price, each metric's final, min and max value, average and peak CPU,
        memory and GPU use (busy CPU cores, MiB, busy GPUs; each against what it had) with hints of clear under-use,
        and the output files with their datum URLs.

        For an execution that hasn't finished, it fails with NOT_FINISHED: follow it with get_execution_status.

        Args:
            execution: The execution's ID, URL or counter (#57 or 57, with project), or "latest": the newest finished
                execution.
            project: The project's ID, owner/name, URL or name; needed for a counter. With "latest", only this
                project's executions count.
            step: The step's name, as list_steps gives it. With "latest", only this step's executions count.
            only_mine: Whether "latest" counts only the current user's executions.
        """
        api = get_request_api(settings)
        execution_id = await resolve_reference(
            api, execution, project, step=step, only_mine=only_mine, statuses=ENDED_STATUSES
        )
        with report_execution_not_found(execution, project_argument="project"):
            return await fetch_report(api, execution_id)

    @mcp.tool
    async def stop_execution(execution: str, project: str | None = None) -> StopResult:
        """
        Stop a queued or running execution. This changes data: confirm with the user first, unless they asked to
        stop this very execution. A running execution stops after its code is signalled, so it is "stopping" for
        a while; check with get_execution_status. It needs a Valohai token that can make changes (scope `api`).

        Args:
            execution: The execution's ID, URL or counter (#57 or 57, with project).
            project: The project's ID, owner/name, URL or name; needed for a counter.
        """
        api = get_request_api(settings)
        execution_id = await resolve_execution_id(api, execution, project)
        with report_execution_not_found(execution, project_argument="project"):
            return await stop(api, execution_id)
