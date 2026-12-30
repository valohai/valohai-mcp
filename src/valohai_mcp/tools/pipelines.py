import asyncio
import json
from typing import TypedDict

import httpx
from fastmcp import FastMCP
from fastmcp.exceptions import ToolError

from valohai_mcp.api import JSONObject, JSONValue, ValohaiAPI
from valohai_mcp.auth import get_request_api
from valohai_mcp.settings import Settings
from valohai_mcp.tools.context import fetch_project, project_name
from valohai_mcp.tools.projects import CommitInfo, find_commit, summarize_commit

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


def describe_nodes(template: JSONObject, steps: dict[str, JSONObject]) -> list[PipelineNode]:
    nodes: list[PipelineNode] = []
    for node in template["nodes"]:
        # Deployment and other non-step nodes need not refer to a step.
        step = node.get("step")
        environment = node.get("override", {}).get("environment")
        if step in steps:
            environment = environment or steps[step].get("environment")
        nodes.append({"name": node["name"], "type": node["type"], "step": step, "environment": environment})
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


def register(mcp: FastMCP, *, settings: Settings) -> None:
    @mcp.tool
    async def list_pipelines(project: str, commit: str | None = None, branch: str | None = None) -> Pipelines:
        """
        List pipeline definitions in valohai.yaml, their nodes and parameters, and the full commit identifier.
        Use get_context for recent runs and list_steps for individual steps.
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
