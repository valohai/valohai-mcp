import json
from uuid import UUID

import pytest
import respx
from fastmcp.exceptions import ToolError
from fastmcp.utilities.tests import ASGIServer

from tests.conftest import VALID_TOKEN

PROJECT_ID = "0193f1c2-6a7e-7d10-9c44-2b8f5e1a7c03"
PIPELINE_ID = "0193f1c2-6a7e-7d10-9c44-2b8f5e1a7c04"
EXECUTION_ID = "0193f1c2-6a7e-7d10-9c44-2b8f5e1a7c05"
PROJECT = {"id": PROJECT_ID, "name": "churn", "owner": {"username": "acme"}}
TRAIN = {"id": "a", "name": "train", "type": "execution", "status": "error"}
SCORE = {"id": "b", "name": "score", "type": "execution", "status": "stopped", "execution": None}
EDGE = {
    "source_node": "a",
    "source_type": "output",
    "source_key": "model.pt",
    "target_node": "b",
    "target_type": "input",
    "target_key": "model",
}
EXECUTION = {
    "id": EXECUTION_ID,
    "counter": 42,
    "status": "error",
    "duration": 3.2,
    "n_outputs": 1,
    "environment": {"name": "GPU"},
    "cumulative_metadata": {"_time": 1, "accuracy": 0, "valid": False},
}
PIPELINE = {
    "id": PIPELINE_ID,
    "project": PROJECT,
    "counter": 3,
    "title": "Train and score",
    "status": "error",
    "urls": {"display": f"https://valohai.test/p/acme/churn/pipeline/{PIPELINE_ID}/"},
    "nodes": [SCORE, {**TRAIN, "execution": EXECUTION}],
    "edges": [{**EDGE, "id": "edge"}],
}


async def call(server: ASGIServer, tool: str, **arguments) -> dict:
    async with server.client(headers={"Authorization": f"Bearer {VALID_TOKEN}"}) as client:
        result = await client.call_tool(tool, {"pipeline": PIPELINE_ID, **arguments})
    return result.structured_content


async def test_report_by_counter(server: ASGIServer, valohai_api: respx.MockRouter):
    valohai_api.get("projects/acme/churn/").respond(json=PROJECT)
    valohai_api.get(f"pipelines/{PROJECT_ID}:3/", params={"include": "environment"}).respond(json=PIPELINE)
    output = {"name": "checkpoints/epoch-1", "id": "datum-1"}
    valohai_api.get("data/", params__contains={"output_pipeline": PIPELINE_ID}).respond(
        json={"results": [{**output, "output_execution_id": EXECUTION_ID}]}
    )
    events = [{"stream": "stdout", "message": "saved"}, {"stream": "status", "message": "error"}]
    valohai_api.get("executions/multi_events/", params__contains={"id": EXECUTION_ID}).respond(
        json={"events": {EXECUTION_ID: {"events": events, "truncated": False}}}
    )
    assert await call(server, "get_pipeline_report", pipeline="=3", project="acme/churn") == {
        "id": PIPELINE_ID,
        "project": "acme/churn",
        "counter": 3,
        "title": "Train and score",
        "status": "error",
        "url": PIPELINE["urls"]["display"],
        "nodes": [
            {
                **TRAIN,
                "execution": {
                    "id": EXECUTION_ID,
                    "reference": "#42",
                    "status": "error",
                    "duration": 3.2,
                    "metadata": {"accuracy": 0, "valid": False},
                    "environment": "GPU",
                    "outputs": [output],
                    "log_tail": ["[stdout] saved"],
                },
            },
            SCORE,
        ],
        "nodes_total": 2,
        "edges": [EDGE],
        "edges_total": 1,
        "edges_omitted": 0,
        "next_offset": None,
    }


async def test_report_reused_execution(server: ASGIServer, valohai_api: respx.MockRouter):
    # The original execution's outputs belong to another pipeline, not this one.
    nodes = [{**node, "execution": EXECUTION} for node in (TRAIN, SCORE)]
    valohai_api.get(f"pipelines/{PIPELINE_ID}/").respond(json={**PIPELINE, "nodes": nodes})
    valohai_api.get("data/", params__contains={"output_pipeline": PIPELINE_ID}).respond(json={"results": []})
    output = {"id": "datum-1", "name": "model.pt"}
    fallback = valohai_api.get("data/", params__contains={"output_execution": EXECUTION_ID}).respond(
        json={"results": [output]}
    )
    result = await call(server, "get_pipeline_report", log_tail=0, metadata_keys=["accuracy", "loss"])
    first, second = [node["execution"] for node in result["nodes"]]
    assert first == second
    assert first["outputs"] == [output]
    assert first["metadata"] == {"accuracy": 0}
    assert first["metadata_missing"] == ["loss"]
    assert first["logs_skipped"]
    assert fallback.call_count == 1


async def test_report_pages_keep_incoming_edges(server: ASGIServer, valohai_api: respx.MockRouter):
    nodes = [{**SCORE, "id": f"{i:02}"} for i in range(31)]
    edges = [{**EDGE, "source_node": "00", "target_node": "01", "target_key": "界" * 200}] * 120
    edges.append({**EDGE, "source_node": "01", "target_node": "30"})
    valohai_api.get(f"pipelines/{PIPELINE_ID}/").respond(json={**PIPELINE, "nodes": nodes[::-1], "edges": edges})
    seen = []
    omitted = 0
    while True:
        page = await call(server, "get_pipeline_report", offset=len(seen))
        assert len(json.dumps(page, ensure_ascii=False, separators=(",", ":")).encode()) <= 32 * 1024
        assert page["nodes"]
        seen.extend(page["nodes"])
        omitted += page["edges_omitted"]
        if page["next_offset"] is None:
            break
        assert page["next_offset"] == len(seen) < len(nodes)
    assert seen == nodes
    assert omitted > 0
    assert page["edges"] == [edges[-1]]


async def test_follow_running_pipeline(server: ASGIServer, valohai_api: respx.MockRouter):
    train = {**TRAIN, "status": "started"}
    metrics = {"_time": 1, "accuracy": 0, "large": "x" * 1024}
    run = {**EXECUTION, "status": "started", "cumulative_metadata": metrics}
    detail = {**PIPELINE, "status": "started", "nodes": [SCORE, {**train, "execution": run}]}
    route = valohai_api.get(f"pipelines/{PIPELINE_ID}/").respond(json=detail)
    with pytest.raises(ToolError, match="NOT_FINISHED"):
        await call(server, "get_pipeline_report")
    url = f"https://elsewhere.test/p/acme/churn/pipeline/{PIPELINE_ID}/?tab=1#graph"
    first = await call(server, "get_pipeline_status", pipeline=url)
    cursor = first["next_cursor"]
    train_status = {**train, "execution_id": EXECUTION_ID, "metrics": {"accuracy": 0}, "metrics_omitted": 1}
    assert first == {
        "id": PIPELINE_ID,
        "counter": 3,
        "status": "started",
        "nodes_total": 2,
        "next_offset": None,
        "nodes": [
            train_status,
            {
                "id": "b",
                "name": "score",
                "type": "execution",
                "status": "stopped",
                "execution_id": None,
                "metrics": {},
                "metrics_omitted": 0,
            },
        ],
        "next_cursor": cursor,
    }
    detail["nodes"].reverse()
    metrics["_time"] = 2
    route.respond(json=detail)
    assert await call(server, "get_pipeline_status", since_cursor=cursor) == {**first, "nodes": []}
    metrics["accuracy"] = 0.9
    route.respond(json=detail)
    changed = await call(server, "get_pipeline_status", since_cursor=cursor)
    assert changed["nodes"] == [{**train_status, "metrics": {"accuracy": 0.9}}]
    assert changed["next_cursor"] != cursor
    route.respond(json={**detail, "status": "stopped"})
    assert await call(server, "get_pipeline_status", since_cursor=changed["next_cursor"]) == {
        **changed,
        "status": "stopped",
        "nodes": [],
    }
    assert route.call_count == 5


async def test_cursor_is_bound_to_pipeline_and_page(server: ASGIServer, valohai_api: respx.MockRouter):
    nodes = [{**SCORE, "id": f"{i:02}"} for i in range(31)]
    other = str(UUID(int=4))
    for key in (PIPELINE_ID, other):
        valohai_api.get(f"pipelines/{key}/").respond(json={**PIPELINE, "id": key, "nodes": nodes[::-1]})
    first = await call(server, "get_pipeline_status")
    last = await call(server, "get_pipeline_status", offset=first["next_offset"])
    assert [n["id"] for n in first["nodes"] + last["nodes"]] == [n["id"] for n in nodes]
    assert last["next_offset"] is None
    for kwargs in ({"pipeline": other}, {"offset": first["next_offset"]}):
        with pytest.raises(ToolError, match="Invalid since_cursor"):
            await call(server, "get_pipeline_status", since_cursor=first["next_cursor"], **kwargs)
