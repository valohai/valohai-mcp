import pytest
import respx
from fastmcp.exceptions import ToolError
from fastmcp.utilities.tests import ASGIServer

from tests.conftest import VALID_TOKEN

EXECUTION_ID = "01a1c489-5007-5aec-d38e-8f0d2d843605"
WEB_URL = f"https://valohai.test/p/alice/gpu-test/execution/{EXECUTION_ID}/"
EXECUTION = {
    "id": EXECUTION_ID,
    "counter": 4,
    "title": "GPU check",
    "step": "train",
    "status": "error",
    "status_detail": None,
    "project": "01a1c465-6093-fcd7-4b90-e6a6718273e0",
    "creator_name": "alice",
    "ctime": "2026-11-10T08:18:15.688684Z",
    "end_time": "2026-11-10T08:18:26.085289Z",
    "duration": 10.26,
    "urls": {"display": WEB_URL},
}
EXECUTION_DETAIL = {
    **EXECUTION,
    "project": {"id": EXECUTION["project"], "name": "gpu-test"},
    "commit": {"identifier": "4601587", "description": "heads/main-0-g4601587"},
    "image": "pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime",
    "environment": {"name": "CPU machine", "has_gpu": False},
    "command": "python train.py {parameters}",
    "interpolated_command": "python train.py --device=cuda",
    "parameters": {"device": "cuda"},
    "inputs": [{"name": "cifar10", "urls": ["https://example.com/cifar-10-python.tar.gz"]}],
}


@pytest.mark.parametrize(
    ("tool_arguments", "expected_status_query"),
    [
        ({}, {}),
        ({"status": "error"}, {"status": "error"}),
    ],
)
async def test_list_executions(
    server: ASGIServer,
    valohai_api: respx.MockRouter,
    tool_arguments: dict[str, str],
    expected_status_query: dict[str, str],
):
    """List the user's own executions, newest first; with optional status filtering."""
    list_route = valohai_api.get("executions/").respond(json={"next": None, "previous": None, "results": [EXECUTION]})

    async with server.client(headers={"Authorization": f"Bearer {VALID_TOKEN}"}) as client:
        result = await client.call_tool("list_executions", tool_arguments)

    assert dict(list_route.calls.last.request.url.params) == {
        "ordering": "-ctime",
        "limit": "10",
        "no_count": "1",
        "creator": "1",
        **expected_status_query,
    }
    assert result.structured_content == {
        "result": [
            {
                "id": EXECUTION_ID,
                "counter": 4,
                "title": "GPU check",
                "step": "train",
                "status": "error",
                "status_detail": None,
                "project": EXECUTION["project"],
                "creator": "alice",
                "created": "2026-11-10T08:18:15.688684Z",
                "ended": "2026-11-10T08:18:26.085289Z",
                "duration_seconds": 10.26,
                "web_url": WEB_URL,
            },
        ],
    }


async def test_list_executions_by_step(server: ASGIServer, valohai_api: respx.MockRouter):
    list_route = valohai_api.get("executions/").respond(json={"next": None, "previous": None, "results": []})

    async with server.client(headers={"Authorization": f"Bearer {VALID_TOKEN}"}) as client:
        await client.call_tool("list_executions", {"step": "train"})

    assert dict(list_route.calls.last.request.url.params) == {
        "ordering": "-ctime",
        "limit": "10",
        "no_count": "1",
        "creator": "1",
        "step": "train",
    }


async def test_latest_failure_details(server: ASGIServer, valohai_api: respx.MockRouter):
    list_route = valohai_api.get("executions/").respond(json={"next": None, "previous": None, "results": [EXECUTION]})
    valohai_api.get(f"executions/{EXECUTION_ID}/").respond(json=EXECUTION_DETAIL)
    valohai_api.get(f"executions/{EXECUTION_ID}/status-events/").respond(
        json={
            "total": 1,
            "status_events": [
                {
                    "stream": "status",
                    "message": "container finished with return code 1",
                    "time": "2026-11-10T08:18:26.032000",
                },
            ],
        },
    )
    valohai_api.get(f"executions/{EXECUTION_ID}/alerts/").respond(json=[])
    valohai_api.get(f"executions/{EXECUTION_ID}/events/").respond(
        json={
            "total": 300,
            "limit": 150,
            "truncated": True,
            "events": [
                {
                    "stream": "stderr",
                    "message": "RuntimeError: Found no NVIDIA driver on your system.",
                    "time": "2026-11-10T08:18:25.907000",
                },
            ],
        },
    )

    async with server.client(headers={"Authorization": f"Bearer {VALID_TOKEN}"}) as client:
        result = await client.call_tool("get_execution_failure_details", {})

    # Only the user's own failures are searched, newest first
    assert dict(list_route.calls.last.request.url.params) == {
        "status": "error",
        "ordering": "-ctime",
        "limit": "1",
        "no_count": "1",
        "creator": "1",
    }
    assert result.structured_content == {
        "execution": {
            "id": EXECUTION_ID,
            "counter": 4,
            "title": "GPU check",
            "step": "train",
            "status": "error",
            "status_detail": None,
            "project": "gpu-test",
            "creator": "alice",
            "created": "2026-11-10T08:18:15.688684Z",
            "ended": "2026-11-10T08:18:26.085289Z",
            "duration_seconds": 10.26,
            "web_url": WEB_URL,
        },
        "what_ran": {
            "commit": "4601587",
            "commit_description": "heads/main-0-g4601587",
            "image": "pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime",
            "environment": "CPU machine",
            "environment_has_gpu": False,
            "command": "python train.py --device=cuda",
            "parameters": {"device": "cuda"},
            "inputs": [{"name": "cifar10", "urls": ["https://example.com/cifar-10-python.tar.gz"]}],
        },
        "alerts": [],
        "status_log": ["2026-11-10T08:18:26.032000 [status] container finished with return code 1"],
        "log_tail": {
            "note": "Last 1 of about 300 log lines.",
            "lines": ["2026-11-10T08:18:25.907000 [stderr] RuntimeError: Found no NVIDIA driver on your system."],
        },
    }


@pytest.mark.parametrize(
    "url",
    [
        WEB_URL,
        f"{WEB_URL}#log",  # the web app's tabs are URL fragments
    ],
)
async def test_failure_details_by_url(server: ASGIServer, valohai_api: respx.MockRouter, url: str):
    """The execution can be given as its URL."""
    valohai_api.get(f"executions/{EXECUTION_ID}/").respond(json=EXECUTION_DETAIL)
    valohai_api.get(f"executions/{EXECUTION_ID}/status-events/").respond(json={"total": 0, "status_events": []})
    valohai_api.get(f"executions/{EXECUTION_ID}/alerts/").respond(json=[])
    valohai_api.get(f"executions/{EXECUTION_ID}/events/").respond(
        json={"total": 0, "limit": 150, "truncated": False, "events": []},
    )

    async with server.client(headers={"Authorization": f"Bearer {VALID_TOKEN}"}) as client:
        result = await client.call_tool("get_execution_failure_details", {"execution": url})

    assert result.structured_content["execution"]["id"] == EXECUTION_ID


@pytest.mark.parametrize("counter", ["#4", "4"])
async def test_failure_details_by_counter(server: ASGIServer, valohai_api: respx.MockRouter, counter: str):
    """The execution can be given as its counter in a project."""
    # the API takes <project ID>:<counter> wherever it takes an execution's ID
    execution = f"{EXECUTION['project']}:4"
    valohai_api.get(f"executions/{execution}/").respond(json=EXECUTION_DETAIL)
    valohai_api.get(f"executions/{execution}/status-events/").respond(json={"total": 0, "status_events": []})
    valohai_api.get(f"executions/{execution}/alerts/").respond(json=[])
    valohai_api.get(f"executions/{execution}/events/").respond(
        json={"total": 0, "limit": 150, "truncated": False, "events": []},
    )

    async with server.client(headers={"Authorization": f"Bearer {VALID_TOKEN}"}) as client:
        result = await client.call_tool(
            "get_execution_failure_details",
            {"execution": counter, "project_id": EXECUTION["project"]},
        )

    assert result.structured_content["execution"]["id"] == EXECUTION_ID


async def test_failure_details_counter_needs_project(server: ASGIServer, valohai_api: respx.MockRouter):
    """Counters are numbered per project, so a counter without project_id is refused."""
    async with server.client(headers={"Authorization": f"Bearer {VALID_TOKEN}"}) as client:
        with pytest.raises(ToolError) as error:
            await client.call_tool("get_execution_failure_details", {"execution": "#4"})

    assert "#4" in str(error.value), "the message names the reference"
    assert "project_id" in str(error.value), "the message says what to pass with a counter"


async def test_failure_details_unknown_reference(server: ASGIServer, valohai_api: respx.MockRouter):
    async with server.client(headers={"Authorization": f"Bearer {VALID_TOKEN}"}) as client:
        with pytest.raises(ToolError) as error:
            await client.call_tool("get_execution_failure_details", {"execution": "latest"})

    message = str(error.value)
    assert "latest" in message, "the message names the reference"
    assert all(form in message for form in ("ID", "URL", "counter")), "the message lists the accepted forms"
