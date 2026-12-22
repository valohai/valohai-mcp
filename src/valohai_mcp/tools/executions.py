import asyncio
import re
from collections.abc import Callable, Collection, Generator
from contextlib import contextmanager
from dataclasses import dataclass
from http import HTTPStatus
from typing import Literal, NamedTuple, NotRequired, TypedDict
from urllib.parse import urlsplit
from uuid import UUID

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError

from valohai_mcp.api import JSONObject, JSONValue, QueryParams, ValohaiAPI, ValohaiAPIError
from valohai_mcp.auth import get_request_api
from valohai_mcp.settings import Settings

LOG_TAIL_LINES = 150
STATUS_LOG_LINES = 100
MAX_LOG_LINE_LENGTH = 500
MAX_ENVIRONMENT_DESCRIPTION_LENGTH = 200
MAX_LISTED_EXECUTIONS = 50
# runs fetched at a time when searching for an execution the API can't filter for exactly, such as one of an exact
# step: the API's step filter matches by prefix
EXECUTION_SEARCH_PAGE_SIZE = 20
EXECUTION_SEARCH_MAX_PAGES = 3
MAX_METRICS = 200
MAX_INPUT_GROUPS = 20
MAX_INPUT_SOURCES = 20
MAX_INPUT_NAME_LENGTH = 200
URI_SCHEME = re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]{0,31}):")
DATUM_URI = re.compile(r"datum://([0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12})")

# the API's status filter values; "incomplete" covers created, queued, started and stopping
ExecutionStatus = Literal["created", "queued", "started", "stopping", "stopped", "error", "complete", "incomplete"]


class ExecutionReference(TypedDict):
    id: str
    counter: int
    step: str
    status: str
    project: str  # Project ID for input producers and list results, name for execution details


class ExecutionSummary(ExecutionReference):
    title: str
    status_detail: str | None
    creator: str
    created: str
    ended: str | None
    duration_seconds: float | None
    web_url: str


class ExecutionPage(TypedDict):
    executions: list[ExecutionSummary]
    next_offset: int | None


class ExecutionFilters(TypedDict, total=False):
    """Query parameters of the executions endpoint that narrow the list; None means unset."""

    creator: int | None
    project: str | None
    status: ExecutionStatus | None
    step: str | None
    ctime_before: str | None
    using_datum: str | None
    tags: list[str] | None


class DatumSource(TypedDict):
    datum: str
    available: bool
    producer: ExecutionReference | None


class OtherSource(TypedDict):
    scheme: str | None
    dataset_version_id: NotRequired[str]
    model_version_id: NotRequired[str]


class DatasetVersionSource(TypedDict):
    scheme: Literal["dataset"]
    dataset_version_id: str
    dataset_version: str | None
    datums: list[DatumSource]
    datums_omitted: int


class ExecutionInput(TypedDict):
    name: str
    sources: list[DatumSource | DatasetVersionSource | OtherSource]
    sources_omitted: int


class ExecutionInputs(TypedDict):
    inputs: list[ExecutionInput]
    inputs_omitted: int


class WhatRan(TypedDict):
    commit: str | None
    commit_description: str | None
    commit_url: str | None  # None for ad-hoc commits and Git hosts the API doesn't know
    image: str
    environment: str
    environment_gpu_spec: str | None  # free text an admin enters, such as "4x V100"; None when blank
    environment_description: str | None  # free text an admin enters, such as "4 cores, 16GB memory"; None when blank
    environment_spot: bool  # spot instances can be interrupted
    runtime_config: JSONValue  # resources and options the run asked for, such as Kubernetes devices or Slurm gpus
    command: str
    parameters: JSONValue
    inputs: list[JSONObject]


class LogTail(TypedDict):
    note: str
    lines: list[str]


class Metric(TypedDict):
    final: float
    min: float
    max: float


class ResourceUsage(TypedDict):
    peak: float
    total: float | None  # None when Valohai doesn't know what the execution had


class Usage(TypedDict):
    """An execution's peak usage of each resource; None for a resource with no data."""

    cpu_cores: ResourceUsage | None
    memory_mib: ResourceUsage | None
    gpus: ResourceUsage | None
    gpu_memory_mib: ResourceUsage | None


class ComparedExecution(TypedDict):
    execution: ExecutionSummary
    what_ran: WhatRan
    price_usd: float  # an estimate while the execution runs
    peak_usage: Usage | None  # None when Valohai recorded no stats
    metrics: dict[str, Metric]
    metrics_left_out: int
    metrics_omitted: int


class ExecutionComparison(TypedDict):
    baseline: ComparedExecution
    candidate: ComparedExecution


class FailureDetails(TypedDict):
    execution: ExecutionSummary
    what_ran: WhatRan
    peak_usage: Usage | None  # None when Valohai recorded no stats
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


def truncate(text: str, max_length: int) -> str:
    """`text` cut to `max_length` characters, marked with [...] when cut."""
    return f"{text[:max_length]} [...]" if len(text) > max_length else text


def format_log_line(event: JSONObject) -> str:
    message = event["message"]
    if len(message) > MAX_LOG_LINE_LENGTH:
        message = f"{message[:MAX_LOG_LINE_LENGTH]} [...]"
    return f"{event['time']} [{event['stream']}] {message}"


async def fetch_current_user_id(api: ValohaiAPI) -> int:
    me = await api.get("users/me/")
    return me["id"]


def execution_query_params(filters: ExecutionFilters, limit: int, offset: int) -> QueryParams:
    params: QueryParams = {
        "ordering": "-ctime",
        "limit": min(max(limit, 1), MAX_LISTED_EXECUTIONS),
        "no_count": 1,
    }
    if offset:
        params["offset"] = offset
    if (creator := filters.get("creator")) is not None:
        params["creator"] = creator
    if (project := filters.get("project")) is not None:
        params["project"] = project
    if (status := filters.get("status")) is not None:
        params["status"] = status
    if (step := filters.get("step")) is not None:
        params["step"] = step
    if (ctime_before := filters.get("ctime_before")) is not None:
        params["ctime_before"] = ctime_before
    if (using_datum := filters.get("using_datum")) is not None:
        params["using_datum"] = using_datum
    if tags := filters.get("tags"):
        params["tags"] = tags
    return params


async def fetch_executions(
    api: ValohaiAPI,
    *,
    filters: ExecutionFilters,
    limit: int,
    offset: int = 0,
) -> list[ExecutionSummary]:
    body = await api.get("executions/", execution_query_params(filters, limit, offset))
    return [summarize_execution(e) for e in body["results"]]


def datum_id_from_reference(reference: str) -> str:
    try:
        return str(UUID(reference.strip().removeprefix("datum://")))
    except ValueError:
        raise ToolError(
            f"{reference!r} doesn't refer to a datum. Give the datum's ID (UUID) or a datum://<UUID> reference."
        ) from None


def execution_id_from_reference(reference: str, *, project_argument: str = "project_id") -> str:
    """The execution ID in an execution's ID or URL (…/execution/<id>/).

    `project_argument` is the name of the tool's argument that a counter needs, for the hint.
    """
    if "/execution/" in reference:
        # the path only: the web app's tabs are URL fragments (#log)
        return urlsplit(reference).path.split("/execution/")[1].strip("/")
    try:
        UUID(reference)
    except ValueError:
        raise ToolError(
            f"{reference!r} doesn't refer to an execution. Give the execution's ID, its URL, or its counter "
            f"(#57) with {project_argument}."
        ) from None
    return reference


def counter_from_reference(reference: str) -> int | None:
    """The counter in a counter reference (#57 or 57); None for any other reference."""
    counter = reference.removeprefix("#")
    return int(counter) if counter.isdigit() else None


def api_execution_id(reference: str, project_id: str | None, *, project_argument: str = "project_id") -> str:
    """How the API addresses the execution that an ID, URL or counter (#57 or 57, in project_id) refers to.

    The API takes <project ID>:<counter> wherever it takes an execution's ID. `project_argument` is the name of the
    tool's argument that a counter needs, for the hint.
    """
    counter = counter_from_reference(reference)
    if counter is None:
        return execution_id_from_reference(reference, project_argument=project_argument)
    if project_id is None:
        raise ToolError(
            f"Execution {reference} is a counter, and counters are numbered per project: pass the project's ID as "
            "project_id, or give the execution's ID or URL instead."
        )
    return f"{project_id}:{counter}"


async def fetch_execution_id(  # ruff: ignore[too-many-arguments]  # the keywords narrow "latest"
    api: ValohaiAPI,
    reference: str,
    project_id: str | None,
    *,
    creator: int | None,
    step: str | None = None,
    statuses: Collection[str] | None = None,
) -> str:
    """
    How the API addresses `reference`: "latest" (the newest execution, of `step` and with one of `statuses` if
    given), or any reference `api_execution_id` takes.
    """
    if reference != "latest":
        return api_execution_id(reference, project_id)

    filters: ExecutionFilters = {"creator": creator, "project": project_id, "step": step}
    search = await find_latest_execution(api, filters=filters, statuses=statuses)
    if search.execution_id is not None:
        return search.execution_id
    if step is None and statuses is None:
        raise ToolError('No executions to use as "latest".')

    looked_for = describe_latest(step, statuses)
    if search.exhausted:
        raise ToolError(f'No {looked_for} to use as "latest".')
    raise ToolError(
        f"No {looked_for} among the {search.searched} newest executions searched; give the execution explicitly."
    )


def describe_latest(step: str | None, statuses: Collection[str] | None) -> str:
    """What "latest" looked for, for an error message, such as 'execution of step "train"'."""
    description = "execution"
    step_description = f' of step "{step}"' if step else ""
    status_description = f" with a status of {', '.join(statuses)}" if statuses else ""
    return "".join((description, step_description, status_description))


@dataclass(frozen=True)
class ExecutionSearch:
    """What `find_execution` found, and how far it searched."""

    execution_id: str | None  # None when nothing matched
    exhausted: bool  # with no match, whether the executions ran out before the search limit
    searched: int  # how many executions were read


async def find_execution(
    api: ValohaiAPI, *, filters: ExecutionFilters, matches: Callable[[ExecutionSummary], bool]
) -> ExecutionSearch:
    """The newest execution that matches `filters` and `matches`."""
    searched = 0
    for _ in range(EXECUTION_SEARCH_MAX_PAGES):
        executions = await fetch_executions(api, filters=filters, limit=EXECUTION_SEARCH_PAGE_SIZE, offset=searched)
        searched += len(executions)
        if (found_id := next((execution["id"] for execution in executions if matches(execution)), None)) is not None:
            return ExecutionSearch(found_id, exhausted=False, searched=searched)
        if len(executions) < EXECUTION_SEARCH_PAGE_SIZE:  # no more executions
            return ExecutionSearch(None, exhausted=True, searched=searched)
    return ExecutionSearch(None, exhausted=False, searched=searched)


async def find_latest_execution(
    api: ValohaiAPI, *, filters: ExecutionFilters, statuses: Collection[str] | None = None
) -> ExecutionSearch:
    """The newest execution that matches `filters`, with its step matched exactly, and with one of `statuses` if given."""
    step = filters.get("step")
    if step is None and statuses is None:
        latest = await fetch_executions(api, filters=filters, limit=1)
        return ExecutionSearch(latest[0]["id"] if latest else None, exhausted=True, searched=len(latest))

    # the API's step filter matches by prefix (train also finds train-large), and its status filter takes one status
    def matches(execution: ExecutionSummary) -> bool:
        if step is not None and execution["step"] != step:
            return False
        return statuses is None or execution["status"] in statuses

    return await find_execution(api, filters=filters, matches=matches)


async def fetch_latest_execution_id(api: ValohaiAPI, *, filters: ExecutionFilters) -> str | None:
    """The ID of the newest execution that matches `filters`, with its step matched exactly; None if none does."""
    return (await find_latest_execution(api, filters=filters)).execution_id


async def fetch_previous_execution_id(api: ValohaiAPI, other: JSONObject, *, creator: int | None) -> str:
    """The execution before `other` (an execution's detail) in the same project and step, by `creator` if given."""
    filters: ExecutionFilters = {
        "creator": creator,
        "project": other["project"]["id"],
        "step": other["step"],
        "ctime_before": other["ctime"],
    }
    search = await find_execution(
        api,
        filters=filters,
        # the API's step filter matches by prefix, and ctime_before includes `other` itself
        matches=lambda execution: execution["id"] != other["id"] and execution["step"] == other["step"],
    )
    if search.execution_id is not None:
        return search.execution_id
    if search.exhausted:
        raise ToolError(
            f"No earlier execution of step {other['step']} than #{other['counter']} in this project, so there "
            "is nothing to compare it with. Give the baseline explicitly."
        )
    raise ToolError(
        f"No execution of step {other['step']} found among the {search.searched} runs before #{other['counter']}. "
        f"Give the baseline execution explicitly."
    )


async def fetch_stats(api: ValohaiAPI, execution_id: str) -> JSONObject | None:
    """An execution's resource usage stats (`{"stats": …}`), or None when it recorded none."""
    # the API answers 204 No Content, read as {}, when the execution has no stats
    return await api.get(f"executions/{execution_id}/stats/") or None


def describe_resource(
    readings: dict[str, JSONObject], used_key: str, total_key: str, *, divisor: int = 1, digits: int
) -> dict[str, float | None] | None:
    """
    One resource's use in each of `readings` (stats readings by name: "peak", and others such as "current"), and its
    total, divided by `divisor`; None when it has no data. Whether it has data, and its total, come from the peak.
    """
    peak = readings["peak"]
    # the API leaves out or nulls the fields it has no data for, such as GPU fields without GPUs
    used = peak.get(used_key)
    if used is None:
        return None
    # a 0 total means unknown: some VM dispatch runs report 0
    total = peak.get(total_key) or None
    # a 0 peak against an unknown total wasn't recorded, such as version 1 GPU memory or some VM dispatch runs' memory
    if used == 0 and total is None:
        return None
    values = {name: reading.get(used_key) for name, reading in readings.items()}
    return {
        **{name: round(value / divisor, digits) if value is not None else None for name, value in values.items()},
        "total": round(total / divisor, digits) if total is not None else None,
    }


def describe_resources(version: int, readings: dict[str, JSONObject]) -> dict[str, dict[str, float | None] | None]:
    """
    The use of CPU, memory and GPU in each of `readings` (stats readings by name, one of them "peak"), against what
    the execution had, as in Usage: busy CPU cores, MiB, and busy GPUs.
    """
    if version == 1:
        # version 1 stats derive num_cpus from the peak CPU usage, not from what the execution had
        readings = {name: {**reading, "num_cpus": None} for name, reading in readings.items()}
    return {
        "cpu_cores": describe_resource(readings, "cpu_usage", "num_cpus", digits=2),
        "memory_mib": describe_resource(readings, "memory_usage_kb", "memory_total_kb", divisor=1024, digits=1),
        # GPU use is averaged over the GPUs on VMs but summed on Kubernetes; with one GPU, both are GPUs busy
        "gpus": (
            describe_resource(readings, "gpu_usage", "num_gpus", digits=2)
            if readings["peak"].get("num_gpus") == 1
            else None
        ),
        "gpu_memory_mib": describe_resource(
            readings, "gpu_memory_usage_kb", "gpu_memory_total_kb", divisor=1024, digits=1
        ),
    }


def describe_usage(stats: JSONObject | None) -> Usage | None:
    """An execution's peak usage of CPU, memory and GPU from its stats, against what it had."""
    if stats is None:
        return None
    return describe_resources(stats["stats"]["version"], {"peak": stats["stats"]["peak"]})


@dataclass(frozen=True)
class FetchedExecution:
    """What the API gives about one side of a comparison."""

    detail: JSONObject
    metadata_stream: list[JSONObject]
    stats: JSONObject | None  # None when Valohai recorded no stats


@contextmanager
def report_execution_not_found(
    reference: str, side: str | None = None, *, project_argument: str = "project_id"
) -> Generator[None]:
    """Turn a 404 for the execution given as `reference` (one side of a comparison, if `side`) into a ToolError.

    `project_argument` is the name of the tool's argument that a counter needs, for the hint.
    """
    try:
        yield
    except ValohaiAPIError as error:
        if error.status_code != HTTPStatus.NOT_FOUND:
            raise
        side_note = f" ({side})" if side is not None else ""
        raise ToolError(
            f"Execution \"{reference}\"{side_note} wasn't found, or you don't have access to it. "
            f"Check the ID, URL or counter, and {project_argument} for a counter."
        ) from error


async def fetch_compared_execution(
    api: ValohaiAPI, execution_id: str, *, side: str, reference: str
) -> FetchedExecution:
    """The detail, metadata stream and stats of one side (`side`, given as `reference`) of a comparison."""
    # a 404 from metadata/ or stats/ can arrive before the detail's
    with report_execution_not_found(reference, side):
        detail, metadata_stream, stats = await asyncio.gather(
            api.get(f"executions/{execution_id}/", {"include": "input_sources"}),
            api.get(f"executions/{execution_id}/metadata/"),
            fetch_stats(api, execution_id),
        )
    return FetchedExecution(detail, metadata_stream, stats)


def describe_compared_execution(fetched: FetchedExecution, metric_keys: list[str] | None) -> ComparedExecution:
    """One side of a comparison, from what the API gave about it; only the metrics in `metric_keys` if given."""
    metrics, metrics_left_out, metrics_omitted = summarize_metrics(fetched.detail, fetched.metadata_stream, metric_keys)
    return {
        "execution": summarize_execution(fetched.detail),
        "what_ran": describe_what_ran(fetched.detail),
        "price_usd": fetched.detail["price"],
        "peak_usage": describe_usage(fetched.stats),
        "metrics": metrics,
        "metrics_left_out": metrics_left_out,
        "metrics_omitted": metrics_omitted,
    }


def describe_what_ran(detail: JSONObject) -> WhatRan:
    """
    What an execution ran, from its detail:
    code, image, environment, runtime config, command, parameters and inputs.
    """
    commit = detail["commit"]
    environment = detail["environment"]
    interpolated_command = detail["interpolated_command"]  # None when the parameters can't be interpolated
    return {
        "commit": commit["identifier"] if commit is not None else None,
        "commit_description": commit["description"] if commit is not None else None,
        "commit_url": commit["public_url"] if commit is not None else None,
        "image": detail["image"],
        "environment": environment["name"],
        "environment_gpu_spec": environment["gpu_spec"] or None,
        "environment_description": truncate(environment["description"], MAX_ENVIRONMENT_DESCRIPTION_LENGTH) or None,
        "environment_spot": environment["spot"],
        "runtime_config": detail["runtime_config"],
        "command": interpolated_command if interpolated_command is not None else detail["command"],
        "parameters": detail["parameters"],
        "inputs": describe_inputs(detail["inputs"]),
    }


def describe_inputs(inputs: list[JSONObject]) -> list[JSONObject]:
    """
    An execution's inputs, with each source's URLs left out: they repeat the input's own.
    A plain URL's source repeats its URL too, so it's left out;
    other sources keep their URI, such as a wildcard or a parameter template.
    """
    return [
        {
            **input_,
            "sources": [
                {k: v for k, v in source.items() if k != "urls"}
                for source in input_["sources"]
                if not is_plain_url(source)
            ],
        }
        for input_ in inputs
    ]


async def fetch_input_detail(api: ValohaiAPI, path: str, params: QueryParams | None = None) -> JSONObject | None:
    """Missing or inaccessible inputs shouldn't hide the rest of the execution's provenance."""
    try:
        return await api.get(path, params)
    except ValohaiAPIError as error:
        if error.authentication_failed or error.status_code not in {HTTPStatus.NOT_FOUND, HTTPStatus.FORBIDDEN}:
            raise
        return None


async def fetch_datum_source(api: ValohaiAPI, datum_id: str) -> DatumSource:
    uri = f"datum://{datum_id}"
    datum = await fetch_input_detail(api, f"data/{datum_id}/")
    if datum is None:
        return {"datum": uri, "available": False, "producer": None}

    producer = datum["output_execution"]
    source: DatumSource = {"datum": uri, "available": not datum["purged"], "producer": None}
    if producer is not None:  # An uploaded datum, for example, has no producing execution.
        source["producer"] = {
            "id": producer["id"],
            "project": producer["project"],
            "counter": producer["counter"],
            "step": producer["step"],
            "status": producer["status"],
        }
    return source


class DatasetExpansion(NamedTuple):
    version_id: str
    datum_ids: list[str]
    omitted: int


def expand_dataset_source(source: JSONObject, limit: int) -> DatasetExpansion:
    datum_ids = []
    omitted = 0
    for url in source.get("urls") or []:
        if not isinstance(url, str) or not (match := DATUM_URI.fullmatch(url)):
            continue
        if len(datum_ids) < limit:
            datum_ids.append(match[1].lower())
        else:
            omitted += 1
    return DatasetExpansion(source["dataset_version_id"], datum_ids, omitted)


def summarize_input_source(
    source: JSONObject | DatasetExpansion, versions: dict[str, str], datums: dict[str, DatumSource]
) -> DatumSource | DatasetVersionSource | OtherSource:
    if isinstance(source, DatasetExpansion):
        return {
            "scheme": "dataset",
            "dataset_version_id": source.version_id,
            "dataset_version": versions.get(source.version_id),
            "datums": [datums[datum_id] for datum_id in source.datum_ids],
            "datums_omitted": source.omitted,
        }
    if (datum_id := source.get("datum_id")) is not None:
        return datums[datum_id]
    scheme = URI_SCHEME.match(source.get("uri") or "")
    summary: OtherSource = {"scheme": scheme[1].lower() if scheme else None}
    if (dataset_version_id := source.get("dataset_version_id")) is not None:
        summary["dataset_version_id"] = dataset_version_id
    if (model_version_id := source.get("model_version_id")) is not None:
        summary["model_version_id"] = model_version_id
    return summary


def is_plain_url(source: JSONObject) -> bool:
    """Whether an input source is nothing but a URL that expanded to itself."""
    # urls is missing when nothing was expanded, such as a wildcard that matched no files
    return source.keys() <= {"uri", "urls"} and source.get("urls") == [source["uri"]]


def is_number(value: JSONValue) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def summarize_metrics(
    detail: JSONObject, stream: list[JSONObject], keys: list[str] | None
) -> tuple[dict[str, Metric], int, int]:
    """
    Summarize an execution's numeric metrics, from its detail and its metadata stream; only `keys` if given.

    Returns:
        A tuple of:
        - the metrics: each one's final value, from the detail's cumulative metadata,
          and its min and max over the stream
        - how many metadata keys were left out because their values aren't numbers
        - how many numeric metrics were left out by the cap
    """
    cumulative_metadata = detail["cumulative_metadata"] or {}  # None before the execution prints any metadata
    # _time is when the metadata was printed, not a metric
    final_values = {
        key: value for key, value in cumulative_metadata.items() if key != "_time" and (keys is None or key in keys)
    }
    numeric_final_values = {key: value for key, value in final_values.items() if is_number(value)}
    # at most MAX_METRICS of them, in the API's order
    capped_final_values = list(numeric_final_values.items())[:MAX_METRICS]
    # each range starts at the final value, which counts too, in case the stream was read before the detail
    metrics: dict[str, Metric] = {
        key: {"final": final, "min": final, "max": final} for key, final in capped_final_values
    }
    # widen the ranges in one pass over the stream
    for line in stream:
        for key, value in line.items():
            metric = metrics.get(key)
            # a metric's earlier values aren't always numbers: Valohai stores NaN and infinity as "nan" and "inf"
            if metric is not None and is_number(value):
                metric["min"] = min(metric["min"], value)
                metric["max"] = max(metric["max"], value)
    left_out = len(final_values) - len(numeric_final_values)
    omitted = len(numeric_final_values) - len(capped_final_values)
    return metrics, left_out, omitted


async def fetch_execution_inputs(api: ValohaiAPI, execution_id: str) -> ExecutionInputs:
    detail = await api.get(f"executions/{execution_id}/", {"include": "input_sources"})
    inputs = detail["inputs"]
    groups = []
    remaining = MAX_INPUT_SOURCES
    for item in inputs[:MAX_INPUT_GROUPS]:
        sources = item["sources"][:remaining]
        groups.append((item, sources))
        remaining -= len(sources)

    # Reserve a slot for each direct occurrence before expanding datasets in input order.
    datum_ids = [s["datum_id"] for _, sources in groups for s in sources if s.get("datum_id") is not None]
    version_ids = set()
    for _, sources in groups:
        for index, source in enumerate(sources):
            if source.get("dataset_version_id") is not None and source.get("model_version_id") is None:
                expansion = expand_dataset_source(source, MAX_INPUT_SOURCES - len(datum_ids))
                sources[index] = expansion
                version_ids.add(expansion.version_id)
                datum_ids.extend(expansion.datum_ids)

    versions: dict[str, str] = {}
    datums: dict[str, DatumSource] = {}

    async def fetch_version(version_id: str) -> None:
        version = await fetch_input_detail(
            api, f"dataset-versions/{version_id}/", {"only": "name,dataset", "exclude": "files"}
        )
        if version is not None:
            versions[version_id] = f"dataset://{version['dataset']['name']}/{version['name']}"

    async def fetch_datum(datum_id: str) -> None:
        datums[datum_id] = await fetch_datum_source(api, datum_id)

    await asyncio.gather(
        *(fetch_version(version_id) for version_id in version_ids),
        *(fetch_datum(datum_id) for datum_id in set(datum_ids)),
    )
    return {
        "inputs": [
            {
                "name": truncate(item["name"], MAX_INPUT_NAME_LENGTH),
                "sources": [summarize_input_source(source, versions, datums) for source in sources],
                "sources_omitted": len(item["sources"]) - len(sources),
            }
            for item, sources in groups
        ],
        "inputs_omitted": len(inputs) - len(groups),
    }


async def fetch_failure_details(api: ValohaiAPI, execution_id: str) -> FailureDetails:
    detail, status_events, alerts, stats, events = await asyncio.gather(
        api.get(f"executions/{execution_id}/", {"include": "input_sources"}),
        api.get(f"executions/{execution_id}/status-events/", {"limit": STATUS_LOG_LINES}),
        api.get(f"executions/{execution_id}/alerts/"),
        fetch_stats(api, execution_id),
        api.get(f"executions/{execution_id}/events/", {"limit": LOG_TAIL_LINES}),
    )
    log_events = events["events"]
    return {
        "execution": summarize_execution(detail),
        "what_ran": describe_what_ran(detail),
        "peak_usage": describe_usage(stats),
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
    async def list_executions(  # ruff: ignore[too-many-arguments]  # filters are MCP tool parameters
        only_mine: bool = True,
        project_id: str | None = None,
        status: ExecutionStatus | None = None,
        step: str | None = None,
        limit: int = 10,
        *,
        tags: list[str] | None = None,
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
            tags: Only executions with all of these tags, counting tags from their task and pipeline.
        """
        api = get_request_api(settings)
        creator = await fetch_current_user_id(api) if only_mine else None
        return await fetch_executions(
            api,
            filters={"creator": creator, "project": project_id, "status": status, "step": step, "tags": tags},
            limit=limit,
        )

    @mcp.tool
    async def find_executions_by_input(
        datum: str,
        project_id: UUID,
        limit: int = 10,
        offset: int = 0,
    ) -> ExecutionPage:
        """
        Find executions in project_id that specified the datum URI directly as an input, newest first.
        Results cover all creators and statuses, including failed runs, but exclude runs that used the datum
        only through a dataset, model version, wildcard, storage URL or metadata query.

        Pass next_offset as offset until next_offset is null. Deduplicate by execution ID across pages.
        Pages aren't a snapshot: changes to the matching runs can shift later pages.

        Args:
            datum: The input datum's ID (UUID) or datum://<UUID>; datum aliases aren't supported.
            project_id: Search only this project, given by its ID (UUID).
            limit: How many API rows to ask for, at most 50. The page may contain fewer unique executions.
            offset: Where to start: 0 for the first page, then the previous page's next_offset.
        """
        api = get_request_api(settings)
        filters: ExecutionFilters = {"project": str(project_id), "using_datum": datum_id_from_reference(datum)}
        body = await api.get("executions/", execution_query_params(filters, limit, offset))
        rows = body["results"]
        unique_rows = {row["id"]: row for row in rows}
        return {
            "executions": [summarize_execution(row) for row in unique_rows.values()],
            # The API paginates raw rows, so advance by their count.
            "next_offset": offset + len(rows) if body["next"] is not None else None,
        }

    @mcp.tool
    async def get_execution_inputs(execution: str, project_id: str | None = None) -> ExecutionInputs:
        """Trace one execution's inputs upstream. For downstream consumers, use find_executions_by_input.

        Returns up to 20 inputs, 20 sources and 20 datums total. Direct datums take priority. Datasets show
        the recorded version ID and URI, resolved datums and how many were omitted. Other sources show their
        URI scheme and any dataset and model version IDs. The dataset_version URI is null if the version
        is missing or inaccessible.

        Missing, inaccessible or purged datums have available=false. Purged datums still show any recorded
        producer. An available datum with producer=null has no recorded producer. Pass a producer's ID to
        continue upstream.

        Args:
            execution: The execution's ID, URL or counter (#57 or 57).
            project_id: The project's ID (UUID), required for a counter.
        """
        api = get_request_api(settings)
        execution_id = api_execution_id(execution, project_id)
        return await fetch_execution_inputs(api, execution_id)

    @mcp.tool
    async def get_execution_failure_details(
        execution: str | None = None,
        project_id: str | None = None,
    ) -> FailureDetails:
        """
        Collect what is needed to explain why an execution failed:
        what was run (step, command, image, environment, runtime config, parameters, inputs with their sources),
        its peak resource usage, the platform status log (setup, container exit code),
        alerts, and the end of the stdout/stderr log.

        peak_usage: each resource's peak and total; CPU and GPUs in cores and GPUs busy, (GPU) memory in MiB.
        Kubernetes totals are pod limits; GPU totals sum all GPUs. Peaks are sampled per resource, so they can
        come from different moments, miss spikes or exceed the total. Peak memory near its total suggests an
        out-of-memory kill. Null: a total when unknown, a resource without data, gpus with more than one GPU,
        peak_usage without stats.

        Args:
            execution: The execution's ID, URL or counter (#57 or 57). Without it, the current user's latest
                failed execution.
            project_id: The ID (UUID) of the project that a counter is in.
        """
        api = get_request_api(settings)
        if execution is None:
            creator = await fetch_current_user_id(api)
            execution = await fetch_latest_execution_id(api, filters={"creator": creator, "status": "error"})
            if execution is None:
                raise ToolError("You have no failed executions.")
        with report_execution_not_found(execution):
            return await fetch_failure_details(api, api_execution_id(execution, project_id))

    @mcp.tool
    async def compare_executions(
        baseline: str = "previous",
        candidate: str = "latest",
        project_id: str | None = None,
        only_mine: bool = True,
        metric_keys: list[str] | None = None,
    ) -> ExecutionComparison:
        """
        Compare two executions side by side:
        for each, which execution it is (step, status, duration),
        what it ran (commit, image, environment, runtime config, command, parameters and inputs with their sources)
        its price in USD (an estimate while it runs), its peak resource usage,
        and its numeric metrics: each one's final value, min and max (metrics_left_out counts other metadata keys).
        Metrics are capped per execution; metrics_omitted counts the numeric metrics past the cap.
        peak_usage: each resource's peak and total; CPU and GPUs in cores and GPUs busy, (GPU) memory in MiB.
        Kubernetes totals are pod limits; GPU totals sum all GPUs. Peaks are sampled per resource, so they can
        come from different moments, miss spikes or exceed the total; while a run runs, they're the peaks so far.
        Null: a total when unknown, a resource without data, gpus with more than one GPU, peak_usage without stats.
        An input's sources name the datum, dataset version or model version it came from,
        or the wildcard or parameter template its URLs were expanded from.
        The same ID means the same data, but two versions can hold the same files:
        compare the input's urls before saying its files changed.
        Without arguments, compares the current user's latest execution with the previous one.

        Args:
            baseline: The execution to compare against: its ID, URL or counter (#57 or 57), "latest" for the
                newest execution, or "previous" for the execution before the candidate in the same project and
                step.
            candidate: The execution to compare: its ID, URL or counter, or "latest".
            project_id: The ID (UUID) of the project that a counter is in.
            only_mine: Whether "latest" and "previous" count only the current user's executions.
            metric_keys: The names of the metrics to return, for example when metrics_omitted isn't zero and a
                needed metric is missing. Default: all, up to the cap.
        """
        api = get_request_api(settings)
        # "latest" and "previous" share the current user; other references don't need it
        relative = baseline in {"latest", "previous"} or candidate == "latest"
        creator = await fetch_current_user_id(api) if only_mine and relative else None
        if baseline == "previous":
            # the baseline depends on the candidate, so they're fetched one after the other
            candidate_id = await fetch_execution_id(api, candidate, project_id, creator=creator)
            fetched_candidate = await fetch_compared_execution(api, candidate_id, side="candidate", reference=candidate)
            baseline_id = await fetch_previous_execution_id(api, fetched_candidate.detail, creator=creator)
            fetched_baseline = await fetch_compared_execution(api, baseline_id, side="baseline", reference=baseline)
        else:
            baseline_id, candidate_id = await asyncio.gather(
                fetch_execution_id(api, baseline, project_id, creator=creator),
                fetch_execution_id(api, candidate, project_id, creator=creator),
            )
            fetched_baseline, fetched_candidate = await asyncio.gather(
                fetch_compared_execution(api, baseline_id, side="baseline", reference=baseline),
                fetch_compared_execution(api, candidate_id, side="candidate", reference=candidate),
            )
        return {
            "baseline": describe_compared_execution(fetched_baseline, metric_keys),
            "candidate": describe_compared_execution(fetched_candidate, metric_keys),
        }
