from http import HTTPStatus
from unittest import mock

import httpx
import pytest
import respx
from fastmcp.exceptions import ToolError
from fastmcp.utilities.tests import ASGIServer

from tests.conftest import VALID_TOKEN
from valohai_mcp.tools import executions
from valohai_mcp.tools.executions import EXECUTION_SEARCH_MAX_PAGES, EXECUTION_SEARCH_PAGE_SIZE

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
    "commit": {"identifier": "4601587", "description": "heads/main-0-g4601587", "public_url": None},
    "image": "pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime",
    "environment": {
        "name": "CPU machine",
        "description": "4 cores, 16GB memory, 50GB storage",
        "has_gpu": False,
        "gpu_spec": "",
        "spot": False,
    },
    "command": "python train.py {parameters}",
    "interpolated_command": "python train.py --device=cuda",
    "parameters": {"device": "cuda"},
    "inputs": [
        {
            "name": "cifar10",
            "urls": ["https://example.com/cifar-10-python.tar.gz"],
            # a plain URL input's source has no ID
            "sources": [
                {
                    "uri": "https://example.com/cifar-10-python.tar.gz",
                    "urls": ["https://example.com/cifar-10-python.tar.gz"],
                },
            ],
        },
    ],
    "price": 0.0,
    "runtime_config": {"autorestart": False, "ignore_purged_datums": False},
    "cumulative_metadata": None,
}
# the API gives input sources only when asked for, so detail mocks answer only requests that ask
DETAIL_PARAMS = {"include": "input_sources"}
VERSION_PARAMS = {"only": "name,dataset", "exclude": "files"}

EXECUTION_SUMMARY = {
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
    assert result.structured_content == {"result": [EXECUTION_SUMMARY]}


async def test_list_executions_by_step_and_tags(server: ASGIServer, valohai_api: respx.MockRouter):
    list_route = valohai_api.get("executions/").respond(json={"next": None, "previous": None, "results": []})

    async with server.client(headers={"Authorization": f"Bearer {VALID_TOKEN}"}) as client:
        await client.call_tool("list_executions", {"step": "train", "tags": ["train", "eval"]})

    query = list_route.calls.last.request.url.params
    assert query.get_list("tags") == ["train", "eval"]
    assert dict(query.remove("tags")) == {
        "ordering": "-ctime",
        "limit": "10",
        "no_count": "1",
        "creator": "1",
        "step": "train",
    }


DATUM_ID = "0192f0a1-2b3c-7d4e-8f90-123456789abc"
BOB_EXECUTION_ID = "01a1c501-0000-7000-8000-000000000000"
BOB_WEB_URL = f"https://valohai.test/p/alice/gpu-test/execution/{BOB_EXECUTION_ID}/"
BOB_EXECUTION = {
    **EXECUTION,
    "id": BOB_EXECUTION_ID,
    "counter": 3,
    "status": "complete",
    "creator_name": "bob",
    "urls": {"display": BOB_WEB_URL},
}
BOB_SUMMARY = {
    **EXECUTION_SUMMARY,
    "id": BOB_EXECUTION_ID,
    "counter": 3,
    "status": "complete",
    "creator": "bob",
    "web_url": BOB_WEB_URL,
}


async def test_find_executions_by_input(server: ASGIServer, valohai_api: respx.MockRouter):
    list_route = valohai_api.get("executions/").mock(
        side_effect=[
            httpx.Response(
                200, json={"results": [EXECUTION] * 50, "next": "https://valohai.test/api/v0/executions/?offset=50"}
            ),
            httpx.Response(200, json={"results": [BOB_EXECUTION], "next": None}),
        ],
    )

    search = {"project_id": EXECUTION["project"], "limit": 500}
    async with server.client(headers={"Authorization": f"Bearer {VALID_TOKEN}"}) as client:
        first_page = await client.call_tool("find_executions_by_input", {**search, "datum": f" datum://{DATUM_ID} "})
        assert first_page.structured_content == {"executions": [EXECUTION_SUMMARY], "next_offset": 50}
        last_page = await client.call_tool(
            "find_executions_by_input",
            {**search, "datum": f"\t{DATUM_ID}\n", "offset": first_page.structured_content["next_offset"]},
        )

    first_query, last_query = (dict(call.request.url.params) for call in list_route.calls)
    common_query = {
        "ordering": "-ctime",
        "limit": "50",
        "no_count": "1",
        "project": EXECUTION["project"],
        "using_datum": DATUM_ID,
    }
    assert first_query == common_query
    assert last_query == {**common_query, "offset": "50"}
    assert last_page.structured_content == {"executions": [BOB_SUMMARY], "next_offset": None}


async def test_get_execution_inputs(server: ASGIServer, valohai_api: respx.MockRouter, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(executions, "MAX_INPUT_GROUPS", 2)
    monkeypatch.setattr(executions, "MAX_INPUT_SOURCES", 9)
    dataset_version_id = "01a25027-f6fb-d094-3ba2-5cc38e1c1967"
    model_version_id = "01a25027-f6fb-d094-3ba2-5cc38e1c1968"
    missing_id = "01a25027-f6fb-d094-3ba2-5cc38e1c1965"
    denied_id = "01a25027-f6fb-d094-3ba2-5cc38e1c1966"
    uploaded_id = "01a25027-f6fb-d094-3ba2-5cc38e1c1963"
    signed = "https://storage.example/file?sig=private"
    source = {"datum_id": DATUM_ID, "uri": f"datum://{DATUM_ID}", "urls": [signed]}
    omitted = {"datum_id": "01a25027-f6fb-d094-3ba2-5cc38e1c1964"}
    inputs = [
        {"name": "train", "urls": [signed], "sources": [source]},
        {
            "name": "validation",
            "sources": [
                source,
                {"datum_id": uploaded_id},
                {"datum_id": missing_id},
                {"datum_id": denied_id},
                {"uri": "dataset://images/v1", "dataset_version_id": dataset_version_id, "urls": [signed]},
                {
                    "uri": "model://classifier/latest",
                    "model_version_id": model_version_id,
                    "dataset_version_id": dataset_version_id,
                    "urls": [f"datum://{DATUM_ID}"],
                },
                {"uri": signed},
                {"query": {"label": "validation"}, "urls": [signed]},
                omitted,
            ],
        },
        {"name": "test", "sources": [omitted]},
    ]
    valohai_api.get(f"dataset-versions/{dataset_version_id}/", params=VERSION_PARAMS).respond(
        json={"dataset": {"name": "images"}, "name": "v1"}
    )
    project = EXECUTION["project"]
    valohai_api.get(f"executions/{project}:4/", params=DETAIL_PARAMS).respond(json={"inputs": inputs})
    producer = {
        "id": BOB_EXECUTION_ID,
        "project": "01a1c501-0000-7000-8000-000000000001",
        "counter": 3,
        "step": "preprocess",
        "status": "complete",
    }
    produced = valohai_api.get(f"data/{DATUM_ID}/").respond(
        json={"purged": False, "output_execution": {**producer, "url": signed}}
    )
    valohai_api.get(f"data/{missing_id}/").respond(404)
    valohai_api.get(f"data/{denied_id}/").respond(403, json={"code": "permission_denied"})
    uploaded = valohai_api.get(f"data/{uploaded_id}/").respond(json={"purged": False, "output_execution": None})

    async with server.client(headers={"Authorization": f"Bearer {VALID_TOKEN}"}) as client:
        result = await client.call_tool("get_execution_inputs", {"execution": "#4", "project_id": project})

    datum = {"datum": f"datum://{DATUM_ID}", "producer": producer, "available": True}
    assert result.structured_content == {
        "inputs": [
            {"name": "train", "sources": [datum], "sources_omitted": 0},
            {
                "name": "validation",
                "sources": [
                    datum,
                    {"datum": f"datum://{uploaded_id}", "producer": None, "available": True},
                    {"datum": f"datum://{missing_id}", "producer": None, "available": False},
                    {"datum": f"datum://{denied_id}", "producer": None, "available": False},
                    {
                        "scheme": "dataset",
                        "dataset_version_id": dataset_version_id,
                        "dataset_version": "dataset://images/v1",
                        "datums": [],
                        "datums_omitted": 0,
                    },
                    {
                        "scheme": "model",
                        "model_version_id": model_version_id,
                        "dataset_version_id": dataset_version_id,
                    },
                    {"scheme": "https"},
                    {"scheme": None},
                ],
                "sources_omitted": 1,
            },
        ],
        "inputs_omitted": 1,
    }
    assert produced.call_count == uploaded.call_count == 1


V3_ID = "01a30000-0000-7000-8000-000000000001"
V4_ID = "01a30000-0000-7000-8000-000000000002"
DATUM_URI = f"datum://{DATUM_ID}"


@pytest.mark.parametrize(("status", "code"), [(403, "authentication_failed"), (500, "internal_server_error")])
@pytest.mark.parametrize(
    "lookup",
    [({"datum_id": DATUM_ID}, f"data/{DATUM_ID}/"), ({"dataset_version_id": V3_ID}, f"dataset-versions/{V3_ID}/")],
)
async def test_input_lookup_error(
    server: ASGIServer, valohai_api: respx.MockRouter, status: int, code: str, lookup: tuple[dict[str, str], str]
):
    source, path = lookup
    inputs = [{"name": "train", "sources": [source]}]
    valohai_api.get(f"executions/{EXECUTION_ID}/", params=DETAIL_PARAMS).respond(json={"inputs": inputs})
    valohai_api.get(path).respond(status, json={"code": code})

    async with server.client(headers={"Authorization": f"Bearer {VALID_TOKEN}"}) as client:
        with pytest.raises(ToolError, match=f"GET {path} failed with HTTP {status}"):
            await client.call_tool("get_execution_inputs", {"execution": EXECUTION_ID})


async def test_get_execution_inputs_datasets(
    server: ASGIServer, valohai_api: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(executions, "MAX_INPUT_SOURCES", 6)
    monkeypatch.setattr(executions, "MAX_INPUT_NAME_LENGTH", 5)
    upload_id = "0192f0a1-2b3c-7d4e-8f90-123456789abd"
    upload_uri = f"datum://{upload_id}"
    invalid = ["https://storage.example/file?sig=private", "datum://alias", f"{DATUM_URI}?sig=private", DATUM_ID]
    alias = {
        "uri": "dataset://observations/latest",
        "dataset_version_id": V3_ID,
        "urls": [*invalid, DATUM_URI, upload_uri, DATUM_URI],
    }
    other = {"uri": "dataset://observations/v4", "dataset_version_id": V4_ID}
    omitted = "datum://0192f0a1-2b3c-7d4e-8f90-123456789abe"
    model = {
        "uri": "model://classifier/v2",
        "model_version_id": "01a30000-0000-7000-8000-000000000003",
        "dataset_version_id": "01a30000-0000-7000-8000-000000000004",
        "urls": [omitted],
    }
    inputs = [
        {"name": "train", "sources": [alias]},
        {
            "name": "test",
            "sources": [
                {**other, "urls": [DATUM_URI, omitted]},
                other,
                model,
                {"datum_id": DATUM_ID},
                {"datum_id": DATUM_ID},
                {"dataset_version_id": "01a30000-0000-7000-8000-000000000005"},
            ],
        },
    ]
    producer = {
        "id": BOB_EXECUTION_ID,
        "project": EXECUTION["project"],
        "counter": 3,
        "step": "preprocess",
        "status": "complete",
    }
    routes = [
        valohai_api.get(f"executions/{EXECUTION_ID}/", params=DETAIL_PARAMS).respond(json={"inputs": inputs}),
        valohai_api.get(f"dataset-versions/{V3_ID}/", params=VERSION_PARAMS).respond(
            json={"dataset": {"name": "observations"}, "name": "v3"}
        ),
        valohai_api.get(f"dataset-versions/{V4_ID}/", params=VERSION_PARAMS).respond(
            json={"dataset": {"name": "observations"}, "name": "v4"}
        ),
        valohai_api.get(f"data/{DATUM_ID}/").respond(json={"purged": True, "output_execution": producer}),
        valohai_api.get(f"data/{upload_id}/").respond(json={"purged": False, "output_execution": None}),
    ]

    async with server.client(headers={"Authorization": f"Bearer {VALID_TOKEN}"}) as client:
        result = await client.call_tool("get_execution_inputs", {"execution": EXECUTION_ID})

    datum = {"datum": DATUM_URI, "producer": producer, "available": False}
    model_source = {
        "scheme": "model",
        "model_version_id": model["model_version_id"],
        "dataset_version_id": model["dataset_version_id"],
    }
    first = {
        "scheme": "dataset",
        "dataset_version_id": V3_ID,
        "dataset_version": "dataset://observations/v3",
        "datums": [datum, {"datum": upload_uri, "producer": None, "available": True}, datum],
        "datums_omitted": 0,
    }
    second = {
        "scheme": "dataset",
        "dataset_version_id": V4_ID,
        "dataset_version": "dataset://observations/v4",
        "datums": [],
        "datums_omitted": 0,
    }
    assert result.structured_content == {
        "inputs": [
            {"name": "train", "sources": [first], "sources_omitted": 0},
            {
                "name": "test",
                "sources": [{**second, "datums": [datum], "datums_omitted": 1}, second, model_source, datum, datum],
                "sources_omitted": 1,
            },
        ],
        "inputs_omitted": 0,
    }
    assert all(route.call_count == 1 for route in routes)


@pytest.mark.parametrize("status", [403, 404])
async def test_inaccessible_dataset_version(server: ASGIServer, valohai_api: respx.MockRouter, status: int):
    source = {"dataset_version_id": V3_ID, "urls": [DATUM_URI]}
    valohai_api.get(f"executions/{EXECUTION_ID}/", params=DETAIL_PARAMS).respond(
        json={"inputs": [{"name": "train", "sources": [source]}]},
    )
    valohai_api.get(f"dataset-versions/{V3_ID}/", params=VERSION_PARAMS).respond(status)
    valohai_api.get(f"data/{DATUM_ID}/").respond(json={"purged": False, "output_execution": None})

    async with server.client(headers={"Authorization": f"Bearer {VALID_TOKEN}"}) as client:
        result = await client.call_tool("get_execution_inputs", {"execution": EXECUTION_ID})

    dataset = {
        "scheme": "dataset",
        "dataset_version_id": V3_ID,
        "dataset_version": None,
        "datums": [{"datum": DATUM_URI, "available": True, "producer": None}],
        "datums_omitted": 0,
    }
    assert result.structured_content == {
        "inputs": [{"name": "train", "sources": [dataset], "sources_omitted": 0}],
        "inputs_omitted": 0,
    }


async def test_latest_failure_details(server: ASGIServer, valohai_api: respx.MockRouter):
    list_route = valohai_api.get("executions/").respond(json={"next": None, "previous": None, "results": [EXECUTION]})
    valohai_api.get(f"executions/{EXECUTION_ID}/", params=DETAIL_PARAMS).respond(json=EXECUTION_DETAIL)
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
    valohai_api.get(f"executions/{EXECUTION_ID}/stats/").respond(
        json={
            "stats": {
                "time": 1795091984.837083,
                "version": 2,
                "peak": {
                    "time": 1795091984.837083,
                    "cpu_usage": 0.0,
                    "num_cpus": 1,
                    # some VM dispatch runs report 0 for both memory used and its total
                    "memory_usage_kb": 0,
                    "memory_total_kb": 0,
                    # without GPUs, the GPU fields are null
                    "gpu_usage": None,
                    "num_gpus": None,
                    "gpu_memory_usage_kb": None,
                    "gpu_memory_total_kb": None,
                    "network_rx_kb": 0,
                    "network_tx_kb": 0,
                },
            },
        },
    )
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
            "commit_url": None,
            "image": "pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime",
            "environment": "CPU machine",
            "environment_gpu_spec": None,
            "environment_description": "4 cores, 16GB memory, 50GB storage",
            "environment_spot": False,
            "runtime_config": {"autorestart": False, "ignore_purged_datums": False},
            "command": "python train.py --device=cuda",
            "parameters": {"device": "cuda"},
            "inputs": [
                {
                    "name": "cifar10",
                    "urls": ["https://example.com/cifar-10-python.tar.gz"],
                    "sources": [],
                },
            ],
        },
        "peak_usage": {
            "cpu_cores": {"peak": 0.0, "total": 1.0},
            "memory_mib": None,
            "gpus": None,
            "gpu_memory_mib": None,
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
    valohai_api.get(f"executions/{EXECUTION_ID}/", params=DETAIL_PARAMS).respond(json=EXECUTION_DETAIL)
    valohai_api.get(f"executions/{EXECUTION_ID}/status-events/").respond(json={"total": 0, "status_events": []})
    valohai_api.get(f"executions/{EXECUTION_ID}/alerts/").respond(json=[])
    valohai_api.get(f"executions/{EXECUTION_ID}/stats/").respond(HTTPStatus.NO_CONTENT)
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
    valohai_api.get(f"executions/{execution}/", params=DETAIL_PARAMS).respond(json=EXECUTION_DETAIL)
    valohai_api.get(f"executions/{execution}/status-events/").respond(json={"total": 0, "status_events": []})
    valohai_api.get(f"executions/{execution}/alerts/").respond(json=[])
    valohai_api.get(f"executions/{execution}/stats/").respond(HTTPStatus.NO_CONTENT)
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


async def test_failure_details_not_found(server: ASGIServer, valohai_api: respx.MockRouter):
    """A missing or inaccessible execution is named by its reference; the API answers 404 for both."""
    # from the local API, for each of the execution's addresses
    not_found = {"message": "Not found.", "code": "not_found"}
    for path in ("", "status-events/", "alerts/", "stats/", "events/"):
        valohai_api.get(f"executions/{EXECUTION_ID}/{path}").respond(HTTPStatus.NOT_FOUND, json=not_found)

    async with server.client(headers={"Authorization": f"Bearer {VALID_TOKEN}"}) as client:
        with pytest.raises(ToolError) as error:
            await client.call_tool("get_execution_failure_details", {"execution": EXECUTION_ID})

    message = str(error.value)
    assert EXECUTION_ID in message, "the message names the reference"
    assert "access" in message, "the message says the execution may exist but be inaccessible"


BASELINE_ID = "01a1c4a2-2c8e-7b51-9d3f-0e6b2a7c4d10"
CANDIDATE_ID = "01a1c4b7-91f0-7c2e-8a45-6d3e1f2b9c88"
# as the executions list gives them
BASELINE = {**EXECUTION, "id": BASELINE_ID, "counter": 5}
CANDIDATE = {**EXECUTION, "id": CANDIDATE_ID, "counter": 6}


def mock_detail(
    valohai_api: respx.MockRouter,
    execution: dict,
    *,
    path_id: str | None = None,
    metadata: list[dict] | None = None,
    stats: dict | None = None,
    **fields,
) -> None:
    """
    Mock the detail of `execution` (a list entry), at its ID or at `path_id`, with `fields` changed,
    its metadata stream (empty by default) and its stats (none recorded by default).
    """
    detail = {**EXECUTION_DETAIL, "id": execution["id"], "counter": execution["counter"], **fields}
    valohai_api.get(f"executions/{path_id or execution['id']}/", params=DETAIL_PARAMS).respond(json=detail)
    valohai_api.get(f"executions/{path_id or execution['id']}/metadata/").respond(json=metadata or [])
    stats_route = valohai_api.get(f"executions/{path_id or execution['id']}/stats/")
    if stats is None:
        stats_route.respond(HTTPStatus.NO_CONTENT)
    else:
        stats_route.respond(json=stats)


def mock_list(valohai_api: respx.MockRouter, *executions: dict) -> respx.Route:
    """Mock the executions list, newest first."""
    return valohai_api.get("executions/").respond(json={"next": None, "previous": None, "results": list(executions)})


async def test_compare_executions(server: ASGIServer, valohai_api: respx.MockRouter):
    """Each execution side by side: which one it is and what it ran."""
    mock_detail(valohai_api, BASELINE, parameters={"learning_rate": 0.01})
    mock_detail(valohai_api, CANDIDATE, parameters={"learning_rate": 0.001})

    async with server.client(headers={"Authorization": f"Bearer {VALID_TOKEN}"}) as client:
        result = await client.call_tool("compare_executions", {"baseline": BASELINE_ID, "candidate": CANDIDATE_ID})

    baseline, candidate = result.structured_content["baseline"], result.structured_content["candidate"]
    assert baseline["execution"]["counter"] == 5
    assert baseline["what_ran"]["parameters"] == {"learning_rate": 0.01}
    assert candidate["execution"]["counter"] == 6
    assert candidate["what_ran"]["parameters"] == {"learning_rate": 0.001}


async def test_compare_different_steps_and_failed_run(server: ASGIServer, valohai_api: respx.MockRouter):
    """Runs of different steps, or a failed run, are compared too, and each side says its step and status."""
    mock_detail(valohai_api, BASELINE, step="train", status="complete")
    mock_detail(valohai_api, CANDIDATE, step="train-large", status="error")

    async with server.client(headers={"Authorization": f"Bearer {VALID_TOKEN}"}) as client:
        result = await client.call_tool("compare_executions", {"baseline": BASELINE_ID, "candidate": CANDIDATE_ID})

    baseline, candidate = result.structured_content["baseline"], result.structured_content["candidate"]
    assert (baseline["execution"]["step"], baseline["execution"]["status"]) == ("train", "complete")
    assert (candidate["execution"]["step"], candidate["execution"]["status"]) == ("train-large", "error")


async def test_compare_price(server: ASGIServer, valohai_api: respx.MockRouter):
    """Each side includes what the execution cost."""
    mock_detail(valohai_api, BASELINE, price=0.42)
    mock_detail(valohai_api, CANDIDATE, price=1.5)

    async with server.client(headers={"Authorization": f"Bearer {VALID_TOKEN}"}) as client:
        result = await client.call_tool("compare_executions", {"baseline": BASELINE_ID, "candidate": CANDIDATE_ID})

    assert result.structured_content["baseline"]["price_usd"] == pytest.approx(0.42)
    assert result.structured_content["candidate"]["price_usd"] == pytest.approx(1.5)


async def test_compare_peak_usage(server: ASGIServer, valohai_api: respx.MockRouter):
    """
    Each side includes its peak use of CPU, memory and GPU against what it had,
    in cores, MiB and GPUs; none when Valohai recorded no stats.
    """
    baseline_stats = {
        "stats": {
            "time": 1795154861.7600946,
            "version": 2,
            "peak": {
                "time": 1795154861.7600946,
                "cpu_usage": 4.5077210230817215,
                "num_cpus": 16,
                "memory_usage_kb": 1027180,
                "memory_total_kb": 64851420,
                "gpu_usage": 0.91,
                "num_gpus": 1,
                "gpu_memory_usage_kb": 1686528,
                "gpu_memory_total_kb": 15728640,
                "network_rx_kb": 969135,
                "network_tx_kb": 3035,
            },
        },
    }
    mock_detail(valohai_api, BASELINE, stats=baseline_stats)
    mock_detail(valohai_api, CANDIDATE)

    async with server.client(headers={"Authorization": f"Bearer {VALID_TOKEN}"}) as client:
        result = await client.call_tool("compare_executions", {"baseline": BASELINE_ID, "candidate": CANDIDATE_ID})

    comparison = result.structured_content
    assert {side: comparison[side]["peak_usage"] for side in ("baseline", "candidate")} == {
        "baseline": {
            "cpu_cores": {"peak": 4.51, "total": 16.0},
            "memory_mib": {"peak": 1003.1, "total": 63331.5},
            "gpus": {"peak": 0.91, "total": 1.0},
            "gpu_memory_mib": {"peak": 1647.0, "total": 15360.0},
        },
        "candidate": None,
    }


async def test_compare_peak_usage_from_version_1_stats(server: ASGIServer, valohai_api: respx.MockRouter):
    """
    Version 1 stats derive the CPU total from the peak CPU use, so the total is unknown; the peak stays.
    Their GPU use is an average over an unknown number of GPUs, so it's left out.
    """
    baseline_stats = {
        "stats": {
            "time": 1796998797.5551658,
            "version": 1,
            "peak": {
                "time": 1796998797.5551658,
                "cpu_usage": 2.178506407633588,
                "num_cpus": 2,
                "memory_usage_kb": 795964,
                "memory_total_kb": 7520708,
                "gpu_usage": 0.0,
                "num_gpus": None,
                "gpu_memory_usage_kb": 0,
                "gpu_memory_total_kb": 0,
                "network_rx_kb": None,
                "network_tx_kb": None,
            },
        },
    }
    mock_detail(valohai_api, BASELINE, stats=baseline_stats)
    mock_detail(valohai_api, CANDIDATE)

    async with server.client(headers={"Authorization": f"Bearer {VALID_TOKEN}"}) as client:
        result = await client.call_tool("compare_executions", {"baseline": BASELINE_ID, "candidate": CANDIDATE_ID})

    assert result.structured_content["baseline"]["peak_usage"] == {
        "cpu_cores": {"peak": 2.18, "total": None},
        "memory_mib": {"peak": 777.3, "total": 7344.4},
        "gpus": None,
        "gpu_memory_mib": None,
    }


async def test_compare_peak_usage_with_several_gpus(server: ASGIServer, valohai_api: respx.MockRouter):
    """
    With more than one GPU, GPU use is left out, since its units depend on what collected the stats;
    GPU memory, summed over the GPUs, stays.
    """
    baseline_stats = {
        "stats": {
            "time": 1794485425.8532956,
            "version": 2,
            "peak": {
                "time": 1794485425.8532956,
                "cpu_usage": 0.00005292282088620762,
                "num_cpus": 48,
                "memory_usage_kb": 1840,
                "memory_total_kb": 195485552,
                "gpu_usage": 0.0,
                "num_gpus": 4,
                "gpu_memory_usage_kb": 0,
                "gpu_memory_total_kb": 62914560,
                "network_rx_kb": 1,
                "network_tx_kb": 0,
            },
        },
    }
    mock_detail(valohai_api, BASELINE, stats=baseline_stats)
    mock_detail(valohai_api, CANDIDATE)

    async with server.client(headers={"Authorization": f"Bearer {VALID_TOKEN}"}) as client:
        result = await client.call_tool("compare_executions", {"baseline": BASELINE_ID, "candidate": CANDIDATE_ID})

    assert result.structured_content["baseline"]["peak_usage"] == {
        "cpu_cores": {"peak": 0.0, "total": 48.0},
        "memory_mib": {"peak": 1.8, "total": 190903.9},
        "gpus": None,
        "gpu_memory_mib": {"peak": 0.0, "total": 61440.0},
    }


async def test_compare_commit_links(server: ASGIServer, valohai_api: respx.MockRouter):
    """A commit on a known Git host has a link; the API gives none for ad-hoc commits and unknown hosts."""
    commit_url = "https://github.com/alice/gpu-test/commit/4601587"
    mock_detail(valohai_api, BASELINE, commit={**EXECUTION_DETAIL["commit"], "public_url": commit_url})
    mock_detail(valohai_api, CANDIDATE)

    async with server.client(headers={"Authorization": f"Bearer {VALID_TOKEN}"}) as client:
        result = await client.call_tool("compare_executions", {"baseline": BASELINE_ID, "candidate": CANDIDATE_ID})

    assert result.structured_content["baseline"]["what_ran"]["commit_url"] == commit_url
    assert result.structured_content["candidate"]["what_ran"]["commit_url"] is None


async def test_compare_gpu_spec(server: ASGIServer, valohai_api: respx.MockRouter):
    """Each side includes its environment's GPU spec as an admin entered it; none when blank."""
    gpu_spec = "1x GPU - NVIDIA T4 Tensor Core (16GB)"  # from staging
    environment = {
        **EXECUTION_DETAIL["environment"],
        "name": "Staging AWS eu-west-1 g4dn.xlarge",
        "has_gpu": True,
        "gpu_spec": gpu_spec,
    }
    mock_detail(valohai_api, BASELINE, environment=environment)
    mock_detail(valohai_api, CANDIDATE)

    async with server.client(headers={"Authorization": f"Bearer {VALID_TOKEN}"}) as client:
        result = await client.call_tool("compare_executions", {"baseline": BASELINE_ID, "candidate": CANDIDATE_ID})

    assert result.structured_content["baseline"]["what_ran"]["environment_gpu_spec"] == gpu_spec
    assert result.structured_content["candidate"]["what_ran"]["environment_gpu_spec"] is None


async def test_compare_runtime_config(server: ASGIServer, valohai_api: respx.MockRouter):
    """Each side includes what its run asked for at runtime, such as GPUs on Kubernetes."""
    # from Valohai's own API tests, trimmed
    runtime_config = {
        "kubernetes": {
            "containers": {
                "workload": {
                    "resources": {"limits": {"cpu": 4, "memory": 256, "devices": {"nvidia.com/gpu": 4}}},
                },
            },
        },
    }
    mock_detail(valohai_api, BASELINE, runtime_config=runtime_config)
    mock_detail(valohai_api, CANDIDATE)

    async with server.client(headers={"Authorization": f"Bearer {VALID_TOKEN}"}) as client:
        result = await client.call_tool("compare_executions", {"baseline": BASELINE_ID, "candidate": CANDIDATE_ID})

    assert result.structured_content["baseline"]["what_ran"]["runtime_config"] == runtime_config


async def test_compare_input_sources(server: ASGIServer, valohai_api: respx.MockRouter):
    """
    Each input includes its sources, whose IDs show where its data came from,
    and whose URIs keep the original wildcard or template;
    sources of plain URLs are left out, since they only repeat the URL.
    """
    # from the local API
    datum_uri = "datum://01a25027-f6fb-d094-3ba2-5cc38e1c1963"
    source = {"uri": datum_uri, "datum_id": "01a25027-f6fb-d094-3ba2-5cc38e1c1963", "urls": [datum_uri]}
    s3_url = "s3://valohai-data-dev/tero/data/01JGN/01JGNMFW6R00GW0X476W5TVBFE/upload/test_file.Qc.txt"
    wildcard = "s3://valohai-tero-dev-2/tero-dataset/*"
    matched = [
        "s3://valohai-tero-dev-2/tero-dataset/dir-1/lorem.txt",
        "s3://valohai-tero-dev-2/tero-dataset/dir-2/lorem.txt",
    ]
    inputs = [
        {"name": "dataset", "urls": [datum_uri], "sources": [source]},
        {"name": "input_files", "urls": [s3_url], "sources": [{"uri": s3_url, "urls": [s3_url]}]},
        {"name": "input_data", "urls": matched, "sources": [{"uri": wildcard, "urls": matched}]},
    ]
    mock_detail(valohai_api, BASELINE, inputs=inputs)
    mock_detail(valohai_api, CANDIDATE)

    async with server.client(headers={"Authorization": f"Bearer {VALID_TOKEN}"}) as client:
        result = await client.call_tool("compare_executions", {"baseline": BASELINE_ID, "candidate": CANDIDATE_ID})

    assert result.structured_content["baseline"]["what_ran"]["inputs"] == [
        {
            "name": "dataset",
            "urls": [datum_uri],
            "sources": [{"uri": datum_uri, "datum_id": "01a25027-f6fb-d094-3ba2-5cc38e1c1963"}],
        },
        {"name": "input_files", "urls": [s3_url], "sources": []},
        {"name": "input_data", "urls": matched, "sources": [{"uri": wildcard}]},
    ]


async def test_compare_final_metrics(server: ASGIServer, valohai_api: respx.MockRouter):
    """Each side includes the final value of each numeric metric, and how many other metadata keys were left out."""
    # from a local test run, trimmed
    cumulative_metadata = {"loss": 0.1495, "_time": 1796376882.174846, "model": "tiny-cnn", "early_stopped": False}
    mock_detail(valohai_api, BASELINE, cumulative_metadata=cumulative_metadata)
    mock_detail(valohai_api, CANDIDATE)

    async with server.client(headers={"Authorization": f"Bearer {VALID_TOKEN}"}) as client:
        result = await client.call_tool("compare_executions", {"baseline": BASELINE_ID, "candidate": CANDIDATE_ID})

    baseline, candidate = result.structured_content["baseline"], result.structured_content["candidate"]
    assert baseline["metrics"] == {"loss": {"final": 0.1495, "min": 0.1495, "max": 0.1495}}
    assert baseline["metrics_left_out"] == 2
    assert candidate["metrics"] == {}
    assert candidate["metrics_left_out"] == 0


async def test_compare_metric_ranges(server: ASGIServer, valohai_api: respx.MockRouter):
    """Each metric includes its min and max over the execution, which can differ from its final value."""
    # from a local test run, trimmed to three epochs of one metric
    metadata = [
        {"val_loss": 1.6567, "_time": "2026-12-04T09:34:42.239000"},
        {"val_loss": 0.7136, "_time": "2026-12-04T09:34:42.239000"},
        {"val_loss": 0.9561, "_time": "2026-12-04T09:34:42.239000"},
    ]
    cumulative_metadata = {"val_loss": 0.9561, "_time": 1796376882.174846}
    mock_detail(valohai_api, BASELINE, cumulative_metadata=cumulative_metadata, metadata=metadata)
    mock_detail(valohai_api, CANDIDATE)

    async with server.client(headers={"Authorization": f"Bearer {VALID_TOKEN}"}) as client:
        result = await client.call_tool("compare_executions", {"baseline": BASELINE_ID, "candidate": CANDIDATE_ID})

    assert result.structured_content["baseline"]["metrics"] == {
        "val_loss": {"final": 0.9561, "min": 0.7136, "max": 1.6567},
    }


async def test_compare_metrics_capped(server: ASGIServer, valohai_api: respx.MockRouter):
    """Metrics past the cap are left out and counted apart from the keys without numeric values."""
    mock_detail(valohai_api, BASELINE, cumulative_metadata={"loss": 0.1495, "val_loss": 0.9561})
    mock_detail(valohai_api, CANDIDATE)

    with mock.patch.object(executions, "MAX_METRICS", 1):
        async with server.client(headers={"Authorization": f"Bearer {VALID_TOKEN}"}) as client:
            result = await client.call_tool("compare_executions", {"baseline": BASELINE_ID, "candidate": CANDIDATE_ID})

    baseline = result.structured_content["baseline"]
    assert baseline["metrics"] == {"loss": {"final": 0.1495, "min": 0.1495, "max": 0.1495}}
    assert baseline["metrics_omitted"] == 1
    assert baseline["metrics_left_out"] == 0


async def test_compare_named_metrics(server: ASGIServer, valohai_api: respx.MockRouter):
    """Naming metrics returns only those, for example to fetch metrics past the cap."""
    cumulative_metadata = {"loss": 0.1495, "val_loss": 0.9561, "accuracy": 0.9413}
    mock_detail(valohai_api, BASELINE, cumulative_metadata=cumulative_metadata)
    mock_detail(valohai_api, CANDIDATE)
    arguments = {"baseline": BASELINE_ID, "candidate": CANDIDATE_ID, "metric_keys": ["val_loss", "accuracy"]}

    async with server.client(headers={"Authorization": f"Bearer {VALID_TOKEN}"}) as client:
        result = await client.call_tool("compare_executions", arguments)

    assert result.structured_content["baseline"]["metrics"] == {
        "val_loss": {"final": 0.9561, "min": 0.9561, "max": 0.9561},
        "accuracy": {"final": 0.9413, "min": 0.9413, "max": 0.9413},
    }


async def test_compare_with_latest(server: ASGIServer, valohai_api: respx.MockRouter):
    """`latest` is the current user's newest execution, in any project."""
    list_route = mock_list(valohai_api, CANDIDATE)
    mock_detail(valohai_api, BASELINE)
    mock_detail(valohai_api, CANDIDATE)

    async with server.client(headers={"Authorization": f"Bearer {VALID_TOKEN}"}) as client:
        result = await client.call_tool("compare_executions", {"baseline": BASELINE_ID, "candidate": "latest"})

    assert dict(list_route.calls.last.request.url.params) == {
        "ordering": "-ctime",
        "limit": "1",
        "no_count": "1",
        "creator": "1",
    }
    assert result.structured_content["candidate"]["execution"]["counter"] == 6


async def test_compare_by_url_and_counter(server: ASGIServer, valohai_api: respx.MockRouter):
    """Each side takes the same references as get_execution_failure_details."""
    mock_detail(valohai_api, BASELINE)
    mock_detail(valohai_api, CANDIDATE, path_id=f"{EXECUTION['project']}:6")

    async with server.client(headers={"Authorization": f"Bearer {VALID_TOKEN}"}) as client:
        result = await client.call_tool(
            "compare_executions",
            {
                "baseline": f"https://valohai.test/p/alice/gpu-test/execution/{BASELINE_ID}/",
                "candidate": "#6",
                "project_id": EXECUTION["project"],
            },
        )

    assert result.structured_content["baseline"]["execution"]["counter"] == 5
    assert result.structured_content["candidate"]["execution"]["counter"] == 6


async def test_compare_with_latest_in_project(server: ASGIServer, valohai_api: respx.MockRouter):
    """With project_id, `latest` is the current user's newest execution in that project."""
    list_route = mock_list(valohai_api, CANDIDATE)
    mock_detail(valohai_api, BASELINE)
    mock_detail(valohai_api, CANDIDATE)

    async with server.client(headers={"Authorization": f"Bearer {VALID_TOKEN}"}) as client:
        await client.call_tool(
            "compare_executions",
            {"baseline": BASELINE_ID, "candidate": "latest", "project_id": EXECUTION["project"]},
        )

    assert list_route.calls.last.request.url.params["project"] == EXECUTION["project"]


async def test_compare_with_previous(server: ASGIServer, valohai_api: respx.MockRouter):
    """`previous` is the current user's execution before the other one, in the same project and step."""
    mock_detail(valohai_api, CANDIDATE)
    list_route = mock_list(
        valohai_api,
        # the API's step filter matches by prefix, and ctime_before includes the execution itself
        CANDIDATE,
        {**EXECUTION, "id": "01a1c4b0-0000-7000-8000-000000000000", "counter": 7, "step": "train-large"},
        BASELINE,
    )
    mock_detail(valohai_api, BASELINE)

    async with server.client(headers={"Authorization": f"Bearer {VALID_TOKEN}"}) as client:
        result = await client.call_tool("compare_executions", {"baseline": "previous", "candidate": CANDIDATE_ID})

    query = list_route.calls.last.request.url.params
    assert (query["creator"], query["project"], query["step"], query["ctime_before"]) == (
        "1",
        EXECUTION["project"],
        "train",
        EXECUTION["ctime"],
    )
    assert result.structured_content["baseline"]["execution"]["counter"] == 5


async def test_compare_with_previous_on_a_later_page(server: ASGIServer, valohai_api: respx.MockRouter):
    """When newer runs of prefix-matching steps fill a page, the search for `previous` goes on to the next one."""
    # the step filter "train" also matches train-large; a page's worth of newer train-large runs push #5 to the
    # second page
    train_large = {**EXECUTION, "id": "01a1c4b0-0000-7000-8000-000000000000", "step": "train-large"}
    pages_by_offset = {
        "0": [
            CANDIDATE,
            *[train_large] * (EXECUTION_SEARCH_PAGE_SIZE - 1)
        ],
        str(EXECUTION_SEARCH_PAGE_SIZE): [BASELINE]
    }  # fmt: skip
    list_route = valohai_api.get("executions/").mock(
        side_effect=lambda request: httpx.Response(
            200,
            json={"next": None, "previous": None, "results": pages_by_offset[request.url.params.get("offset", "0")]},
        ),
    )
    mock_detail(valohai_api, CANDIDATE)
    mock_detail(valohai_api, BASELINE)

    async with server.client(headers={"Authorization": f"Bearer {VALID_TOKEN}"}) as client:
        result = await client.call_tool("compare_executions", {"baseline": "previous", "candidate": CANDIDATE_ID})

    assert list_route.call_count == 2, "the second page is fetched"
    assert result.structured_content["baseline"]["execution"]["counter"] == 5


async def test_compare_with_previous_beyond_the_search_ceiling(server: ASGIServer, valohai_api: respx.MockRouter):
    """The search for `previous` stops after a few full pages, and says it stopped rather than found nothing."""
    page_size = EXECUTION_SEARCH_PAGE_SIZE
    nr_of_executions_to_search = EXECUTION_SEARCH_MAX_PAGES * page_size

    train_large = {**EXECUTION, "id": "01a1c4b0-0000-7000-8000-000000000000", "step": "train-large"}
    first_page = [CANDIDATE, *[train_large] * (page_size - 1)]
    full_page = [train_large] * page_size

    # fill max nr of pages with newer train-large runs, so #5 is never reached
    pages_by_offset = {"0": first_page}
    for offset in range(page_size, nr_of_executions_to_search, page_size):
        pages_by_offset[str(offset)] = full_page
    pages_by_offset[str(nr_of_executions_to_search)] = [BASELINE]  # past the ceiling, so never fetched

    list_route = valohai_api.get("executions/").mock(
        side_effect=lambda request: httpx.Response(
            200,
            json={"next": None, "previous": None, "results": pages_by_offset[request.url.params.get("offset", "0")]},
        ),
    )
    mock_detail(valohai_api, CANDIDATE)

    async with server.client(headers={"Authorization": f"Bearer {VALID_TOKEN}"}) as client:
        with pytest.raises(ToolError) as error:
            await client.call_tool("compare_executions", {"baseline": "previous", "candidate": CANDIDATE_ID})

    assert list_route.call_count == EXECUTION_SEARCH_MAX_PAGES, "the search stops at the ceiling"
    assert str(nr_of_executions_to_search) in str(error.value), "the message says how many runs were searched"


async def test_compare_anyones_executions(server: ASGIServer, valohai_api: respx.MockRouter):
    """With only_mine=False, `latest` and `previous` look at everyone's executions."""
    list_route = mock_list(valohai_api, CANDIDATE, BASELINE)
    mock_detail(valohai_api, BASELINE)
    mock_detail(valohai_api, CANDIDATE)

    async with server.client(headers={"Authorization": f"Bearer {VALID_TOKEN}"}) as client:
        await client.call_tool(
            "compare_executions",
            {"baseline": "previous", "candidate": "latest", "only_mine": False},
        )

    assert list_route.call_count == 2, "both latest and previous are looked up"
    assert all("creator" not in call.request.url.params for call in list_route.calls), "no creator filter"


async def test_compare_by_default(server: ASGIServer, valohai_api: respx.MockRouter):
    """Without arguments, the user's latest execution is compared with the previous one."""
    mock_list(valohai_api, CANDIDATE, BASELINE)
    mock_detail(valohai_api, BASELINE)
    mock_detail(valohai_api, CANDIDATE)

    async with server.client(headers={"Authorization": f"Bearer {VALID_TOKEN}"}) as client:
        result = await client.call_tool("compare_executions", {})

    assert result.structured_content["baseline"]["execution"]["counter"] == 5
    assert result.structured_content["candidate"]["execution"]["counter"] == 6


async def test_compare_fetches_current_user_once(token_server: ASGIServer, valohai_api: respx.MockRouter):
    """`latest` and `previous` both filter by the current user, who is fetched only once.

    In token mode no request is spent on authenticating the client, so every users/me/ request is the tool's own.
    """
    mock_list(valohai_api, CANDIDATE, BASELINE)
    mock_detail(valohai_api, BASELINE)
    mock_detail(valohai_api, CANDIDATE)

    async with token_server.client() as client:
        await client.call_tool("compare_executions", {})

    assert sum(call.request.url.path.endswith("/users/me/") for call in valohai_api.calls) == 1


async def test_compare_without_previous(server: ASGIServer, valohai_api: respx.MockRouter):
    mock_detail(valohai_api, CANDIDATE)
    mock_list(valohai_api, CANDIDATE)

    async with server.client(headers={"Authorization": f"Bearer {VALID_TOKEN}"}) as client:
        with pytest.raises(ToolError) as error:
            await client.call_tool("compare_executions", {"candidate": CANDIDATE_ID})

    message = str(error.value)
    assert "#6" in message, "the message names the candidate"
    assert "train" in message, "the message names the step"


async def test_compare_without_latest(server: ASGIServer, valohai_api: respx.MockRouter):
    mock_list(valohai_api)

    async with server.client(headers={"Authorization": f"Bearer {VALID_TOKEN}"}) as client:
        with pytest.raises(ToolError) as error:
            await client.call_tool("compare_executions", {"baseline": BASELINE_ID})

    assert "latest" in str(error.value), "the message names the reference"


async def test_compare_execution_not_found(server: ASGIServer, valohai_api: respx.MockRouter):
    """A missing or inaccessible execution is named by its side and reference; the API answers 404 for both."""
    mock_detail(valohai_api, BASELINE)
    path_id = f"{EXECUTION['project']}:57"
    # from the local API
    not_found = {"message": "Not found.", "code": "not_found"}
    valohai_api.get(f"executions/{path_id}/").respond(404, json=not_found)
    valohai_api.get(f"executions/{path_id}/metadata/").respond(404, json=not_found)
    valohai_api.get(f"executions/{path_id}/stats/").respond(HTTPStatus.NOT_FOUND, json=not_found)
    arguments = {"baseline": BASELINE_ID, "candidate": "#57", "project_id": EXECUTION["project"]}

    async with server.client(headers={"Authorization": f"Bearer {VALID_TOKEN}"}) as client:
        with pytest.raises(ToolError) as error:
            await client.call_tool("compare_executions", arguments)

    message = str(error.value)
    assert "#57" in message, "the message names the reference"
    assert "candidate" in message, "the message names the side"
    assert "access" in message, "the message says the execution may exist but be inaccessible"
