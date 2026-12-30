import asyncio
import json
from typing import Annotated, Literal, NotRequired, TypedDict

import httpx
from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from pydantic import Field, with_config

from valohai_mcp.api import JSONObject, JSONValue, ValohaiAPI, ValohaiAPIError
from valohai_mcp.auth import get_request_api
from valohai_mcp.settings import Settings
from valohai_mcp.tools.context import fetch_project, project_name
from valohai_mcp.tools.projects import CommitInfo, find_commit, summarize_commit
from valohai_mcp.tools.runs import convert_parameter, fetch_environments, names, resolve_environment

MAX_PIPELINES = 30
MAX_DEFINITION_BYTES = 32 * 1024
TOOL_TIMEOUT = 30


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
    remaining = MAX_DEFINITION_BYTES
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
        Never retry an uncertain start: check get_context.

        Args:
            project: The project's ID, owner/name, URL or name.
            pipeline: A pipeline name from list_pipelines. Give this or inline, never both.
            inline: One-off graph of existing list_steps steps, without editing valohai.yaml. Example:
                {"nodes":[{"name":"a","type":"execution","step":"train",
                "override":{"parameters":[{"name":"epochs","default":5}]}},
                {"name":"b","type":"execution","step":"score"}],
                "edges":[{"source":"a.output.model.bin","target":"b.input.model"}]}.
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
        if len(json.dumps(request)) > MAX_DEFINITION_BYTES:
            raise ToolError("Pipeline preview is too large to confirm. Choose a smaller pipeline.")
        if dry_run:
            return {"dry_run": True, "request": request, "pipeline": None}

        payload.update(project=detail["id"], commit=revision["identifier"])
        if title:
            payload["title"] = title
        created = await create_pipeline(api, path, payload)
        return {"dry_run": False, "request": request, "pipeline": created}
