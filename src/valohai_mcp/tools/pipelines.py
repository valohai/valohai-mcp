import asyncio
import json
import re
from hashlib import blake2s
from itertools import batched
from typing import Annotated, Literal, NotRequired, TypedDict
from urllib.parse import urlsplit

import httpx
from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from pydantic import Field, with_config

from valohai_mcp.api import JSONObject, JSONValue, ValohaiAPI, ValohaiAPIError
from valohai_mcp.auth import get_request_api
from valohai_mcp.settings import Settings
from valohai_mcp.tools.context import ENDED_STATUSES, fetch_project, is_uuid, project_name
from valohai_mcp.tools.executions import truncate
from valohai_mcp.tools.projects import CommitInfo, find_commit, summarize_commit
from valohai_mcp.tools.runs import (
    convert_parameter,
    fetch_environments,
    latest_metadata,
    latest_metrics,
    names,
    resolve_environment,
)

MAX_PIPELINES = 30
MAX_PAGE_BYTES = 32 * 1024
TOOL_TIMEOUT = 30

MAX_NODES = 30
MAX_EDGES = 100
MAX_NAME = 200
MAX_DISPLAY_URL = 512
MAX_OUTPUTS = 8
MAX_CONCURRENT_READS = 8
MAX_KEYS = 16
MAX_KEY_LENGTH = 100
EVENT_LIMIT = 100
MAX_LINE = 160
DEFAULT_TAIL = 20
MAX_VALUE_BYTES = 512
MAX_NODE_METRIC_BYTES = 512
FINGERPRINT_BYTES = 8
MAX_CURSOR_LENGTH = 64 + 2 * FINGERPRINT_BYTES * MAX_NODES

MetadataKeys = Annotated[list[Annotated[str, Field(max_length=MAX_KEY_LENGTH)]], Field(max_length=MAX_KEYS)]


class PipelineNode(TypedDict):
    name: str
    type: str
    step: str | None
    environment: str | None


class PipelineParameter(TypedDict):
    name: str
    type: str | None  # None if a target is missing or targets disagree
    default: JSONValue
    targets: list[str]


class PipelineDefinition(TypedDict):
    name: str
    nodes: list[PipelineNode]
    parameters: list[PipelineParameter]


class Pipelines(TypedDict):
    project: str
    commit: CommitInfo
    pipelines: list[PipelineDefinition]
    pipelines_omitted: int


def definitions(commit: JSONObject, kind: str) -> dict[str, JSONObject]:
    return {item[kind]["name"]: item[kind] for item in commit["config"] if kind in item}


def describe_nodes(
    template: JSONObject, steps: dict[str, JSONObject], environments: JSONObject | None = None
) -> list[PipelineNode]:
    nodes: list[PipelineNode] = []
    errors = []
    for node in template["nodes"]:
        # Deployment and other non-step nodes need not refer to a step.
        step = node.get("step")
        environment = node.get("override", {}).get("environment")
        if environments is not None and node["type"] in {"execution", "task"}:
            if step not in steps:
                raise ToolError(f"Unknown step {step!r} for {node['name']!r}. Choose from: {names(steps)}.")
            environment = resolve_environment(steps[step], environments, environment, errors)
        elif step in steps:
            environment = environment or steps[step].get("environment")
        nodes.append({"name": node["name"], "type": node["type"], "step": step, "environment": environment})
    if errors:
        raise ToolError("Can't run pipeline: " + " ".join(errors))
    return nodes


def parameter_targets(template: JSONObject, steps: dict[str, JSONObject]) -> dict[str, JSONObject]:
    # Targets name the node, not the step. Use the full path rather than splitting names on dots.
    return {
        f"{node['name']}.parameters.{p['name']}": p
        for node in template["nodes"]
        for p in steps.get(node.get("step"), {}).get("parameters", [])
    }


def parameter_type(parameter: JSONObject, targets: dict[str, JSONObject]) -> str | None:
    types = set()
    for path in parameter["targets"]:
        if path not in targets:
            return None
        target = targets[path]
        types.add(target["type"] + ("[]" if "multiple" in target else ""))
    return types.pop() if len(types) == 1 else None


def describe_pipeline(template: JSONObject, steps: dict[str, JSONObject]) -> PipelineDefinition:
    targets = parameter_targets(template, steps)
    return {
        "name": template["name"],
        "nodes": describe_nodes(template, steps),
        "parameters": [
            {
                "name": p["name"],
                "type": parameter_type(p, targets),
                "default": p.get("default"),  # omitted for parameters without a default
                "targets": p["targets"],
            }
            for p in template.get("parameters", [])
        ],
    }


async def list_definitions(api: ValohaiAPI, project: str, commit: str | None, branch: str | None) -> Pipelines:
    detail = await fetch_project(api, project)
    revision = await find_commit(api, detail["id"], commit, branch)
    steps = definitions(revision, "step")
    templates = definitions(revision, "pipeline")
    listed = []
    remaining = MAX_PAGE_BYTES
    for template in templates.values():
        if len(listed) == MAX_PIPELINES:
            break
        definition = describe_pipeline(template, steps)
        size = len(json.dumps(definition))
        if size > remaining:
            continue
        remaining -= size
        listed.append(definition)
    return {
        "project": project_name(detail),
        "commit": summarize_commit(revision),
        "pipelines": listed,
        "pipelines_omitted": len(templates) - len(listed),
    }


# Only this subset of the API's YAML-form graph is safe for caller-supplied definitions.
@with_config(extra="forbid")
class ParameterOverride(TypedDict):
    name: str
    default: JSONValue


@with_config(extra="forbid")
class Overrides(TypedDict):
    parameters: list[ParameterOverride]


@with_config(extra="forbid")
class ExecutionNode(TypedDict):
    name: str
    type: Literal["execution"]
    step: str
    override: NotRequired[Overrides]


@with_config(extra="forbid")
class Connection(TypedDict):
    source: str
    target: str


@with_config(extra="forbid")
class InlineDefinition(TypedDict):
    nodes: Annotated[list[ExecutionNode], Field(min_length=1)]
    edges: list[Connection]


class PipelineRequest(TypedDict):
    project: str
    commit: CommitInfo
    pipeline: str | None
    inline: InlineDefinition | None
    nodes: list[PipelineNode]
    parameters: dict[str, JSONValue]
    title: str | None


class StartedPipeline(TypedDict):
    id: str
    counter: int
    status: str
    url: str


class StartResult(TypedDict):
    dry_run: bool
    request: PipelineRequest
    pipeline: StartedPipeline | None


def pipeline_values(template: JSONObject, steps: dict[str, JSONObject], given: JSONObject) -> JSONObject:
    parameters = {p["name"]: p for p in template.get("parameters", [])}
    for name in given:
        if name not in parameters:
            raise ToolError(f"Unknown pipeline parameter {name!r}. Choose from: {names(parameters)}.")

    targets = parameter_targets(template, steps) if given else {}
    values = {}
    for name, parameter in parameters.items():
        if name not in given:
            # Keep committed defaults as-is; only caller-supplied values need conversion.
            if parameter.get("default") is None:
                raise ToolError(f"Give a value for pipeline parameter {name!r}.")
            values[name] = parameter["default"]
            continue
        if parameter_type(parameter, targets) is None:
            raise ToolError(f"Can't validate {name!r}: check for missing targets or conflicting types in valohai.yaml.")
        # Targets can agree on type but differ in their choices or limits.
        for path in parameter["targets"]:
            values[name] = convert_parameter(targets[path], given[name])
    return values


def graph_with_parameters(template: JSONObject, values: JSONObject) -> JSONObject:
    # create-from-template takes no overrides. Retain the graph and all declarations, even for unchanged
    # parameters. Valohai validates the graph and propagates the values to their targets.
    return {
        "nodes": template["nodes"],
        "edges": template.get("edges", []),
        "parameters": {p["name"]: {"config": p, "expression": values[p["name"]]} for p in template["parameters"]},
    }


def convert_inline_overrides(inline: InlineDefinition, steps: dict[str, JSONObject]) -> None:
    for node in inline["nodes"]:
        if "override" not in node:
            continue
        parameters = {p["name"]: p for p in steps[node["step"]].get("parameters", [])}
        for item in node["override"]["parameters"]:
            name = item["name"]
            if name not in parameters:
                raise ToolError(f"Unknown parameter {name!r} for {node['step']!r}. Choose from: {names(parameters)}.")
            item["default"] = convert_parameter(parameters[name], item["default"])


UNKNOWN_OUTCOME = "The pipeline may have started. Check recent runs with get_context before trying again."


async def create_pipeline(api: ValohaiAPI, path: str, payload: JSONObject) -> StartedPipeline:
    try:
        async with asyncio.timeout(TOOL_TIMEOUT / 2):
            created = await api.post(path, payload)
        return {
            "id": created["id"],
            "counter": created["counter"],
            "status": created["status"],
            "url": created["urls"]["display"],
        }
    except ValohaiAPIError as e:
        if e.status_code < 500:
            raise
        raise ToolError(f"HTTP {e.status_code}: {UNKNOWN_OUTCOME}") from e
    except (TimeoutError, httpx.RequestError, ValueError, KeyError, TypeError) as e:
        raise ToolError(UNKNOWN_OUTCOME) from e


class Output(TypedDict):
    name: str
    id: str


class Execution(TypedDict):
    id: str
    reference: str
    status: str
    duration: float | None
    metadata: JSONObject | None
    metadata_missing: NotRequired[list[str]]
    metadata_omitted: NotRequired[int]
    environment: str
    outputs: list[Output] | None
    outputs_total: NotRequired[int]
    log_tail: list[str] | None
    logs_skipped: NotRequired[bool]
    events_truncated: NotRequired[bool]
    logs_truncated: NotRequired[bool]


class NodeSummary(TypedDict):
    id: str
    name: str
    type: str
    status: str


class Node(NodeSummary):
    execution: Execution | None


class Edge(TypedDict):
    source_node: str
    source_type: str
    source_key: str
    target_node: str
    target_type: str
    target_key: str


class PipelineReport(TypedDict):
    id: str
    project: str
    counter: int
    title: str
    status: str
    url: str
    nodes: list[Node]
    nodes_total: int
    edges: list[Edge]
    edges_total: int
    edges_omitted: int
    next_offset: int | None


async def fetch_pipeline(
    api: ValohaiAPI, pipeline: str, project: str | None, *, include_environment: bool = False
) -> JSONObject:
    if re.fullmatch(r"=[0-9]+", pipeline):
        if not project:
            raise ToolError(f"Pipeline {pipeline} is a project counter. Pass project or give the pipeline ID.")
        project_id = project if is_uuid(project) else (await fetch_project(api, project))["id"]
        identifier = f"{project_id}:{pipeline[1:]}"
    elif is_uuid(pipeline):
        identifier = pipeline
    else:
        # Only use the UUID in a display URL, never the supplied host, query or fragment.
        try:
            identifier = urlsplit(pipeline).path.rpartition("/pipeline/")[2].strip("/")
        except ValueError:
            identifier = ""
        if not is_uuid(identifier):
            raise ToolError("Give a pipeline ID or a counter like =3 with project, or a pipeline URL from get_context.")
    try:
        # include also applies to the executions embedded in the pipeline.
        return await api.get(f"pipelines/{identifier}/", {"include": "environment"} if include_environment else None)
    except ValohaiAPIError as e:
        if e.status_code != 404:
            raise
        raise ToolError(f"Pipeline {pipeline} not found. Check the project and pipeline ID with get_context.") from e


def json_size(value: object) -> int:
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode())


def summarize_execution(execution: JSONObject, keys: list[str] | None, outputs: list[Output]) -> Execution:
    result: Execution = {
        "id": execution["id"],
        "reference": f"#{execution['counter']}",
        "status": execution["status"],
        "duration": execution["duration"],  # None when stopped before running
        "metadata": None,
        "environment": truncate(execution["environment"]["name"], MAX_NAME),
        # No matching data for a nonzero count means the outputs are no longer available.
        "outputs": outputs if outputs or not execution["n_outputs"] else None,
        "log_tail": None,
    }
    if execution["n_outputs"] > len(outputs):
        result["outputs_total"] = execution["n_outputs"]
    metadata = latest_metadata(execution)
    if metadata is None:
        return result
    if keys is not None:
        if missing := [key for key in keys if key not in metadata]:
            result["metadata_missing"] = missing
        metadata = {key: metadata[key] for key in keys if key in metadata}
    shown = {}
    for key, value in metadata.items():
        if len(shown) == MAX_KEYS:
            break
        if len(key) <= MAX_KEY_LENGTH and json_size(value) <= MAX_VALUE_BYTES:
            shown[key] = value
    result["metadata"] = shown
    if omitted := len(metadata) - len(shown):
        result["metadata_omitted"] = omitted
    return result


def embedded_execution(node: JSONObject) -> JSONObject | None:
    # A stopped node may never have started an execution. Other node types have none.
    return node["execution"] if node["type"] == "execution" else None


def summarize_node(node: JSONObject) -> NodeSummary:
    return {
        "id": node["id"],
        "name": truncate(node["name"], MAX_NAME),
        "type": node["type"],
        "status": node["status"],
    }


def report_node(node: JSONObject, executions: dict[str, Execution]) -> Node:
    run = embedded_execution(node)
    return {**summarize_node(node), "execution": None if run is None else executions[run["id"]]}


def summarize_edge(edge: JSONObject) -> Edge:
    return {
        "source_node": edge["source_node"],
        "source_type": edge["source_type"],
        "source_key": truncate(edge["source_key"], MAX_NAME),
        "target_node": edge["target_node"],
        "target_type": edge["target_type"],
        "target_key": truncate(edge["target_key"], MAX_NAME),
    }


def add_logs(result: Execution, page: JSONObject | None, tail: int) -> None:
    if tail == 0:
        result["logs_skipped"] = True
        return
    if page is None:  # no event page for this execution
        return
    if page["truncated"]:
        result["events_truncated"] = True
    events = [event for event in page["events"] if event["stream"] in {"stdout", "stderr"}]
    if len(events) > tail:
        result["logs_truncated"] = True
    result["log_tail"] = [f"[{e['stream']}] {truncate(e['message'], MAX_LINE)}" for e in events[-tail:]]


def summarize_output(datum: JSONObject) -> Output:
    return {"id": datum["id"], "name": truncate(datum["name"], MAX_NAME)}


async def fetch_outputs(api: ValohaiAPI, pipeline_id: str, runs: dict[str, JSONObject]) -> dict[str, list[Output]]:
    # Fetch outputs for the whole graph in one request. Reused executions can belong to another pipeline,
    # and a large run can fill the page, so check against the counts on the embedded executions.
    outputs: dict[str, list[Output]] = {key: [] for key in runs}
    wanted = {key: min(run["n_outputs"], MAX_OUTPUTS) for key, run in runs.items() if run["n_outputs"]}
    if not wanted:
        return outputs

    page = await api.get("data/", {"output_pipeline": pipeline_id, "limit": MAX_NODES * MAX_OUTPUTS, "no_count": 1})
    for datum in page["results"]:
        key = datum["output_execution_id"]
        if key in wanted and len(outputs[key]) < wanted[key]:
            outputs[key].append(summarize_output(datum))

    async def fill(key: str) -> None:
        page = await api.get("data/", {"output_execution": key, "limit": MAX_OUTPUTS, "no_count": 1})
        outputs[key] = [summarize_output(d) for d in page["results"]]

    missing = (key for key, count in wanted.items() if len(outputs[key]) < count)
    for batch in batched(missing, MAX_CONCURRENT_READS, strict=False):
        await asyncio.gather(*(fill(key) for key in batch))
    return outputs


async def fetch_events(api: ValohaiAPI, runs: dict[str, JSONObject], tail: int) -> JSONObject:
    if not tail or not runs:
        return {}
    # multi_events uses repeated id parameters, not a comma-separated list.
    try:
        result = await api.get("executions/multi_events/", {"id": list(runs), "limit": EVENT_LIMIT})
    except ValohaiAPIError as e:
        if e.status_code != 404:
            raise
        return {}  # Deleted executions may no longer have an event page.
    return result["events"]


def fit_page(report: PipelineReport, edges: list[JSONObject], offset: int) -> None:
    # Each edge travels with its target, even when the source was on a different page.
    nodes = report["nodes"]
    limit = MAX_EDGES
    while True:
        targets = {node["id"] for node in nodes}
        incoming = [edge for edge in edges if edge["target_node"] in targets]
        report["edges"] = [summarize_edge(edge) for edge in incoming[:limit]]
        end = offset + len(nodes)
        report["next_offset"] = end if end < report["nodes_total"] else None
        report["edges_omitted"] = len(incoming) - len(report["edges"])
        if json_size(report) <= MAX_PAGE_BYTES:
            return
        if len(nodes) > 1:
            # Keep the requested evidence intact and page the graph instead.
            del nodes[(len(nodes) + 1) // 2 :]
        elif (run := nodes[0]["execution"]) and (lines := run["log_tail"]):
            run["log_tail"] = lines[(len(lines) + 1) // 2 :]
            run["logs_truncated"] = True
        elif report["edges"]:
            limit = len(report["edges"]) // 2
        else:
            raise ToolError("Pipeline node exceeds the report size limit. Retry with metadata_keys=[].")


def node_page(detail: JSONObject, offset: int) -> list[JSONObject]:
    return sorted(detail["nodes"], key=lambda node: node["id"])[offset : offset + MAX_NODES]


async def fetch_report(
    api: ValohaiAPI, detail: JSONObject, keys: list[str] | None, tail: int, offset: int
) -> PipelineReport:
    nodes = node_page(detail, offset)
    runs = {run["id"]: run for node in nodes if (run := embedded_execution(node)) is not None}
    outputs, events = await asyncio.gather(fetch_outputs(api, detail["id"], runs), fetch_events(api, runs, tail))
    executions = {key: summarize_execution(run, keys, outputs[key]) for key, run in runs.items()}
    for key, execution in executions.items():
        add_logs(execution, events.get(key), tail)
    report: PipelineReport = {
        "id": detail["id"],
        "project": truncate(project_name(detail["project"]), MAX_NAME),
        "counter": detail["counter"],
        "title": truncate(detail["title"], MAX_NAME),
        "status": detail["status"],
        "url": truncate(detail["urls"]["display"], MAX_DISPLAY_URL),
        "nodes": [report_node(node, executions) for node in nodes],
        "nodes_total": len(detail["nodes"]),
        "edges": [],
        "edges_total": len(detail["edges"]),
        "edges_omitted": 0,
        "next_offset": None,
    }
    fit_page(report, detail["edges"], offset)
    return report


class NodeStatus(NodeSummary):
    execution_id: str | None
    metrics: JSONObject
    metrics_omitted: int


class PipelineStatus(TypedDict):
    id: str
    counter: int
    status: str
    nodes: list[NodeStatus]
    nodes_total: int
    next_cursor: str
    next_offset: int | None


def node_status(node: JSONObject) -> NodeStatus:
    execution = embedded_execution(node)
    metrics = {}
    omitted = 0
    if execution is not None:
        latest, omitted = latest_metrics(execution)
        remaining = MAX_NODE_METRIC_BYTES
        for key, value in latest.items():
            size = json_size({key: value})
            if size > remaining:
                omitted += 1
                continue
            metrics[key] = value
            remaining -= size
    return {
        **summarize_node(node),
        "execution_id": execution["id"] if execution is not None else None,
        "metrics": metrics,
        "metrics_omitted": omitted,
    }


def pipeline_status(detail: JSONObject, offset: int, cursor: str | None) -> PipelineStatus:
    if offset and (offset % MAX_NODES or offset >= len(detail["nodes"])):
        raise ToolError("Pass next_offset from get_pipeline_status or omit offset for the first page.")
    nodes = node_page(detail, offset)
    # Fixed pages keep the cursor bounded even for very large graphs. Fingerprint only what the client sees.
    prefix = f"{detail['id']}:{offset}:"
    width = 2 * FINGERPRINT_BYTES
    previous = ""
    if cursor is not None:
        previous = cursor.removeprefix(prefix)
        if not cursor.startswith(prefix) or not re.fullmatch(rf"[0-9a-f]{{{width * len(nodes)}}}", previous):
            raise ToolError("Invalid since_cursor for this pipeline or offset. Omit it for a fresh snapshot.")
    changed = []
    fingerprints = []
    for i, node in enumerate(nodes):
        visible = node_status(node)
        fingerprint = blake2s(json.dumps(visible, sort_keys=True).encode(), digest_size=FINGERPRINT_BYTES).hexdigest()
        fingerprints.append(fingerprint)
        if previous[i * width : (i + 1) * width] != fingerprint:
            changed.append(visible)
    end = offset + len(nodes)
    return {
        "id": detail["id"],
        "counter": detail["counter"],
        "status": detail["status"],
        "nodes": changed,
        "nodes_total": len(detail["nodes"]),
        "next_cursor": prefix + "".join(fingerprints),
        "next_offset": end if end < len(detail["nodes"]) else None,
    }


def register(mcp: FastMCP, *, settings: Settings) -> None:
    @mcp.tool
    async def list_pipelines(project: str, commit: str | None = None, branch: str | None = None) -> Pipelines:
        """
        List pipeline definitions in valohai.yaml, their nodes and parameters, and the full commit identifier
        for start_pipeline. Use get_context for recent runs, list_steps for steps to connect in a one-off run.
        A null parameter type means missing or conflicting target types; [] means multiple values. A step without
        an environment uses the project default (list_environments).

        Args:
            project: The project's ID, owner/name, URL or name.
            commit: A fetched identifier or unique prefix. For uploads copy get_context's code.commit including `~`.
            branch: Instead of commit, a fetched branch or tag. Without either, uses the latest fetched Git commit.
        """
        try:
            async with asyncio.timeout(TOOL_TIMEOUT):
                return await list_definitions(get_request_api(settings), project, commit, branch)
        except (TimeoutError, httpx.TimeoutException) as e:
            raise ToolError("Timed out listing pipelines. Try again.") from e

    @mcp.tool(annotations={"readOnlyHint": False, "idempotentHint": False})
    async def start_pipeline(  # ruff: ignore[too-many-arguments, too-many-positional-arguments]
        project: str,
        pipeline: str | None = None,
        inline: InlineDefinition | None = None,
        commit: str | None = None,
        branch: str | None = None,
        parameters: dict[str, JSONValue] | None = None,
        title: str | None = None,
        dry_run: bool = True,
    ) -> StartResult:
        """
        Preview or start one pipeline. Starting changes data, costs money and may deploy a model (scope `api`).
        Confirm the pipeline, exact commit, values and node environments unless the user already specified them.
        Check deployments explicitly. Project defaults are resolved again at start. To launch, pass dry_run=false
        and request.commit.identifier instead of branch. Returns ID, counter, status and URL without waiting.
        Follow the returned ID with get_pipeline_status. Never retry an uncertain start: check get_context.

        Args:
            project: The project's ID, owner/name, URL or name.
            pipeline: A pipeline name from list_pipelines. Give this or inline, never both.
            inline: One-off graph of existing list_steps steps, without editing valohai.yaml. Example:
                {"nodes":[{"name":"a","type":"execution","step":"train",
                "override":{"parameters":[{"name":"epochs","default":5}]}},
                {"name":"b","type":"execution","step":"score"}],
                "edges":[{"source":"a.output.*","target":"b.input.model"}]}.
                Use * to pass all outputs, or a known filename or glob to select files. Never guess filenames.
                Valohai validates the graph on creation.
            commit: Full fetched identifier. A prefix is accepted for preview only.
            branch: Preview the newest fetched commit on this branch or tag instead of passing commit.
            parameters: Pipeline parameters by name; omitted values use the pipeline defaults.
            title: Optional title for the run.
            dry_run: True (default) checks without creating anything, including for deployment pipelines.
        """
        if (pipeline is None) == (inline is None):
            raise ToolError("Give exactly one of pipeline or inline.")
        api = get_request_api(settings)
        # Reserve half the call budget for the non-idempotent POST.
        try:
            async with asyncio.timeout(TOOL_TIMEOUT / 2):
                detail = await fetch_project(api, project)
                revision, environments = await asyncio.gather(
                    find_commit(api, detail["id"], commit, branch), fetch_environments(api, detail["id"])
                )
        except (TimeoutError, httpx.TimeoutException) as e:
            raise ToolError("Timed out checking the pipeline. Nothing started.") from e

        if not dry_run and commit != revision["identifier"]:
            raise ToolError(
                "Preview with dry_run=true, then pass the approved full commit identifier, not a branch or prefix."
            )
        steps = definitions(revision, "step")
        path = "pipelines/"
        if inline is not None:
            if parameters:
                raise ToolError("For inline runs put values in each node's override.parameters, not parameters.")
            nodes = describe_nodes(inline, steps, environments)
            convert_inline_overrides(inline, steps)
            values = {}
            payload = dict(inline)
        else:
            templates = definitions(revision, "pipeline")
            if pipeline not in templates:
                raise ToolError(f"Unknown pipeline {pipeline!r}. Choose from: {names(templates)}.")
            template = templates[pipeline]
            nodes = describe_nodes(template, steps, environments)
            values = pipeline_values(template, steps, parameters or {})
            if parameters:
                payload = graph_with_parameters(template, values)
            else:
                path = "pipelines/create-from-template/"
                payload = {"name": pipeline}

        request: PipelineRequest = {
            "project": project_name(detail),
            "commit": summarize_commit(revision),
            "pipeline": pipeline,
            "inline": inline,
            "nodes": nodes,
            "parameters": values,
            "title": title,
        }
        if len(json.dumps(request)) > MAX_PAGE_BYTES:
            raise ToolError("Pipeline preview is too large to confirm. Choose a smaller pipeline.")
        if dry_run:
            return {"dry_run": True, "request": request, "pipeline": None}

        payload.update(project=detail["id"], commit=revision["identifier"])
        if title:
            payload["title"] = title
        created = await create_pipeline(api, path, payload)
        return {"dry_run": False, "request": request, "pipeline": created}

    register_pipeline_reads(mcp, settings=settings)


def register_pipeline_reads(mcp: FastMCP, *, settings: Settings) -> None:
    @mcp.tool
    async def get_pipeline_status(
        pipeline: str,
        project: str | None = None,
        since_cursor: Annotated[str, Field(max_length=MAX_CURSOR_LENGTH)] | None = None,
        offset: Annotated[int, Field(ge=0)] = 0,
    ) -> PipelineStatus:
        """
        Follow a pipeline without waiting or polling individual executions. Returns the overall status and each
        node's status, execution ID and latest metrics. Poll with since_cursor=next_cursor to get only changed
        nodes. Once complete, error or stopped, use get_pipeline_report for final results, outputs and logs.

        Args:
            pipeline: The pipeline's ID, display URL or counter (=3, with project).
            project: The project's ID, owner/name, URL or name; needed for a counter.
            since_cursor: The next_cursor from the same pipeline and offset. Omit for a snapshot of all nodes on the page.
            offset: Pass this tool's next_offset for more nodes in ID order. Keep a separate cursor for each page.
        """
        try:
            async with asyncio.timeout(TOOL_TIMEOUT):
                detail = await fetch_pipeline(get_request_api(settings), pipeline, project)
                return pipeline_status(detail, offset, since_cursor)
        except (TimeoutError, httpx.TimeoutException) as e:
            raise ToolError("Timed out checking the pipeline. Try again.") from e

    @mcp.tool
    async def get_pipeline_report(
        pipeline: str,
        project: str | None = None,
        metadata_keys: MetadataKeys | None = None,
        log_tail: Annotated[int, Field(ge=0, le=EVENT_LIMIT)] = DEFAULT_TAIL,
        offset: Annotated[int, Field(ge=0)] = 0,
    ) -> PipelineReport:
        """
        Get a finished pipeline's graph and results instead of looking up each execution. Includes status,
        duration, environment, final metadata, output names and datum IDs, and stdout/stderr per execution.
        Use get_pipeline_status while running. Join incoming edges by node ID. Null means unavailable.

        If logs and execution metadata don't explain a result, check the relevant output's file metadata.
        Use outputs[].id as the datum ID in the Valohai REST API, GET /api/v0/data/{id}/, and read metadata.
        No file download is needed. For truncated logs use get_execution_logs. [...] marks shortened text.

        Args:
            pipeline: The pipeline's ID, display URL or counter (=3, with project).
            project: The project's ID, owner/name, URL or name; needed for a counter.
            metadata_keys: Final execution metadata keys to include. Omit for all within limits, [] for none.
            log_tail: Application lines per execution (default 20, zero skips logs).
            offset: Pass next_offset for the next page in node ID order. Null next_offset means done.
        """
        api = get_request_api(settings)
        try:
            async with asyncio.timeout(TOOL_TIMEOUT):
                detail = await fetch_pipeline(api, pipeline, project, include_environment=True)
                if detail["status"] not in ENDED_STATUSES:
                    raise ToolError(
                        f"NOT_FINISHED: Pipeline {pipeline} is {detail['status']}. Check get_pipeline_status."
                    )
                return await fetch_report(api, detail, metadata_keys, log_tail, offset)
        except (TimeoutError, httpx.TimeoutException) as e:
            raise ToolError("Timed out reading the pipeline report. Try again with log_tail=0.") from e
