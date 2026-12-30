import respx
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
