import json

import httpx
import pytest
import respx
from fastmcp.exceptions import ToolError
from fastmcp.utilities.tests import ASGIServer

from tests.conftest import VALID_TOKEN

PROJECT_ID = "01a251ae-5345-a8d1-bd6c-64b8ef068b66"
PROJECT = {"id": PROJECT_ID, "owner": {"username": "acme"}, "name": "churn"}
COMMIT = {
    "identifier": "4c305af6e1c72035643e4743952fa81a4612b972",
    "ref": "main",
    "commit_time": None,
    "ctime": "2026-12-07T18:12:54Z",
}
REVISION = {"identifier": COMMIT["identifier"], "ref": "main", "committed": None, "fetched": COMMIT["ctime"]}
STEPS = [
    {"step": {"name": "fit", "parameters": [{"name": "epochs", "type": "integer", "min": 1}]}},
    {"step": {"name": "score", "environment": "gpu", "parameters": [{"name": "cutoff", "type": "float"}]}},
]
NODES = [{"name": "train", "type": "execution", "step": "fit"}, {"name": "score", "type": "execution", "step": "score"}]
EDGES = [{"source": "train.output.model.bin", "target": "score.input.model"}]
EPOCHS = {"name": "iterations", "default": 2, "targets": ["train.parameters.epochs"]}
CUTOFF = {"name": "threshold", "default": 0.3, "targets": ["score.parameters.cutoff"]}
TEMPLATE = {"name": "build", "nodes": NODES, "edges": EDGES, "parameters": [EPOCHS, CUTOFF]}


def mock_project(api: respx.MockRouter, template: dict = TEMPLATE) -> None:
    api.get("projects/acme/churn/").respond(json=PROJECT)
    api.get("commits/").respond(json={"results": [COMMIT]})
    api.get(f"commits/{COMMIT['identifier']}/").respond(json={**COMMIT, "config": [*STEPS, {"pipeline": template}]})
    api.get("environments/").respond(
        json={"count": 2, "results": [{"slug": "cpu", "is_default": True}, {"slug": "gpu", "is_default": False}]}
    )


async def call(server: ASGIServer, tool: str, **kwargs):
    async with server.client(headers={"Authorization": f"Bearer {VALID_TOKEN}"}) as client:
        result = await client.call_tool(tool, {"project": "acme/churn", **kwargs})
    return result.structured_content


async def test_list_pipelines(server: ASGIServer, valohai_api: respx.MockRouter):
    mixed = {"name": "mixed", "targets": ["train.parameters.epochs", "score.parameters.cutoff"]}
    mock_project(valohai_api, {**TEMPLATE, "parameters": [EPOCHS, mixed]})
    result = await call(server, "list_pipelines", branch="main")
    assert any(c.request.url.params.get("commit_ref") == "main" for c in valohai_api.calls)
    assert result == {
        "project": "acme/churn",
        "commit": REVISION,
        "pipelines_omitted": 0,
        "pipelines": [
            {
                "name": "build",
                "nodes": [{**NODES[0], "environment": None}, {**NODES[1], "environment": "gpu"}],
                "parameters": [{**EPOCHS, "type": "integer"}, {**mixed, "type": None, "default": None}],
            }
        ],
    }


START = {"commit": COMMIT["identifier"], "dry_run": False}
BASE = {"project": PROJECT_ID, "commit": COMMIT["identifier"]}
CREATED = {
    "id": "01a251c3-dfef-7b4e-54cd-c99560b1f3d5",
    "counter": 3,
    "status": "created",
    "urls": {"display": "https://valohai.test/p/acme/churn/pipeline/01a251c3-dfef-7b4e-54cd-c99560b1f3d5/"},
}
STARTED = {"id": CREATED["id"], "counter": 3, "status": "created", "url": CREATED["urls"]["display"]}
REQUEST = {
    "inline": None,
    "project": "acme/churn",
    "pipeline": "build",
    "commit": REVISION,
    "nodes": [{**NODES[0], "environment": "cpu"}, {**NODES[1], "environment": "gpu"}],
    "parameters": {"iterations": 2, "threshold": 0.3},
    "title": None,
}


async def test_preview_then_start_template_with_deployment(server: ASGIServer, valohai_api: respx.MockRouter):
    deployment = {"name": "publish", "type": "deployment"}
    mock_project(valohai_api, {**TEMPLATE, "nodes": [*NODES, deployment]})
    result = await call(server, "start_pipeline", pipeline="build", branch="main")
    assert result == {
        "dry_run": True,
        "request": {**REQUEST, "nodes": [*REQUEST["nodes"], {**deployment, "step": None, "environment": None}]},
        "pipeline": None,
    }
    assert all(c.request.method == "GET" for c in valohai_api.calls)

    # With no overrides Valohai instantiates the named template, including its defaults.
    create = valohai_api.post("pipelines/create-from-template/").respond(201, json=CREATED)
    started = await call(server, "start_pipeline", pipeline="build", **START)
    assert started == {**result, "dry_run": False, "pipeline": STARTED}
    assert json.loads(create.calls.last.request.content) == {**BASE, "name": "build"}


async def test_override_preserves_other_pipeline_defaults(server: ASGIServer, valohai_api: respx.MockRouter):
    mock_project(valohai_api)
    create = valohai_api.post("pipelines/").respond(201, json=CREATED)
    result = await call(server, "start_pipeline", **START, pipeline="build", parameters={"iterations": "5"})
    assert result == {
        "dry_run": False,
        "request": {**REQUEST, "parameters": {"iterations": 5, "threshold": 0.3}},
        "pipeline": STARTED,
    }
    assert json.loads(create.calls.last.request.content) == {
        **BASE,
        "nodes": NODES,
        "edges": EDGES,
        "parameters": {
            "iterations": {"config": EPOCHS, "expression": 5},
            "threshold": {"config": CUTOFF, "expression": 0.3},
        },
    }


async def test_inline_pipeline(server: ASGIServer, valohai_api: respx.MockRouter):
    mock_project(valohai_api)
    create = valohai_api.post("pipelines/").respond(201, json=CREATED)
    train = {**NODES[0], "override": {"parameters": [{"name": "epochs", "default": 5}]}}
    inline = {"nodes": [train, NODES[1]], "edges": EDGES}
    result = await call(server, "start_pipeline", **START, inline=inline)
    assert result == {
        "dry_run": False,
        "request": {**REQUEST, "inline": inline, "pipeline": None, "parameters": {}},
        "pipeline": STARTED,
    }
    assert json.loads(create.calls.last.request.content) == {**BASE, **inline}


@pytest.mark.parametrize(
    ("arguments", "error"),
    [
        ({"pipeline": "build", "commit": "4c30"}, "full commit"),
        ({"pipeline": "build", "parameters": {"iterations": 0}}, "minimum"),
        (
            {"inline": {"nodes": [{**NODES[0], "override": {"parameters": [], "command": "other"}}], "edges": []}},
            "command",
        ),
    ],
)
async def test_refused_before_post(server: ASGIServer, valohai_api: respx.MockRouter, arguments: dict, error: str):
    mock_project(valohai_api)
    with pytest.raises(ToolError, match=error):
        await call(server, "start_pipeline", **{**START, **arguments})
    assert all(c.request.method == "GET" for c in valohai_api.calls)


async def test_no_retry_after_timeout(server: ASGIServer, valohai_api: respx.MockRouter):
    mock_project(valohai_api)
    create = valohai_api.post("pipelines/create-from-template/").mock(side_effect=httpx.ReadTimeout("no response"))
    with pytest.raises(ToolError, match="may have started"):
        await call(server, "start_pipeline", **START, pipeline="build")
    assert create.call_count == 1
