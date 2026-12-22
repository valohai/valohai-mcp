import copy
import json
from http import HTTPStatus

import httpx
import pytest
import respx
from fastmcp.exceptions import ToolError
from fastmcp.utilities.tests import ASGIServer

from tests.conftest import VALID_TOKEN

PROJECT_ID = "01a251ae-5345-a8d1-bd6c-64b8ef068b66"
PROJECT = {
    "id": PROJECT_ID,
    "name": "churn",
    "description": "",
    "owner": {"id": 7, "username": "acme"},
    "urls": {"display": "https://valohai.test/p/acme/churn/"},
    "repositories": [
        {"id": 3, "name": "", "url": "git@github.com:acme/churn.git", "ref": "master, main", "yaml_path": None},
    ],
}
COMMIT = {
    "identifier": "4c305af6e1c72035643e4743952fa81a4612b972",
    "ref": "main",
    "commit_time": "2024-04-30T07:21:29Z",
    "ctime": "2026-12-07T18:12:54.234156Z",
    "config": [
        {
            "step": {
                "name": "train",
                "image": "python:3.14",
                "command": "python train.py {parameters}",
                "parameters": [
                    {"name": "epochs", "default": 10, "optional": False, "type": "integer"},
                    {"name": "learning_rate", "default": 0.05, "optional": False, "type": "float"},
                    {"name": "optimizer", "choices": ["adam", "sgd"], "optional": False, "type": "string"},
                ],
                "inputs": [
                    {"name": "dataset", "default": "s3://acme/data.csv", "optional": False},
                    {"name": "labels", "optional": False},
                ],
            },
        },
    ],
}
ENVIRONMENTS = [
    {"slug": "cpu-small", "name": "default-work", "is_default": True},
    {"slug": "aws-gpu", "name": "GPU", "is_default": False},
]
EXECUTION_ID = "01a251c3-dfef-7b4e-54cd-c99560b1f3d5"
OTHER_EXECUTION_ID = "01a251c5-0b3e-7d21-9f6a-2c8e4b7d1a90"
CREATED_EXECUTION = {
    "id": EXECUTION_ID,
    "counter": 1,
    "status": "queued",
    "urls": {"display": f"https://valohai.test/p/acme/churn/execution/{EXECUTION_ID}/"},
}
ARGUMENTS = {
    "project": "acme/churn",
    "step": "train",
    "branch": "main",
    "parameters": {"epochs": "3", "optimizer": "adam"},
    "inputs": {"labels": "datum://labels"},
}


def page(results: list[dict]) -> dict:
    return {"count": len(results), "next": None, "previous": None, "results": results}


@pytest.fixture
def known_project(valohai_api: respx.MockRouter) -> respx.MockRouter:
    """The project, its environments and one fetched commit, which a fetch finds again."""
    valohai_api.get("projects/acme/churn/").respond(json=PROJECT)
    valohai_api.get("environments/").respond(json=page(ENVIRONMENTS))
    valohai_api.post(f"projects/{PROJECT_ID}/fetch/").respond(201, json={"commits": [{"identifier": "4c305af"}]})
    valohai_api.get("commits/").respond(json=page([COMMIT]))
    valohai_api.get(f"commits/{COMMIT['identifier']}/").respond(json=COMMIT)
    return valohai_api


async def call_start_execution(server: ASGIServer, arguments: dict) -> dict:
    async with server.client(headers={"Authorization": f"Bearer {VALID_TOKEN}"}) as client:
        result = await client.call_tool("start_execution", arguments)
    return result.structured_content


async def test_start_execution(server: ASGIServer, known_project: respx.MockRouter):
    """Fetch the branch, then start the step with the given values converted to their types and the defaults."""
    create_route = known_project.post("executions/").respond(201, json=CREATED_EXECUTION)

    result = await call_start_execution(server, {**ARGUMENTS, "title": "lr test"})

    fetch_request = next(call.request for call in known_project.calls if call.request.url.path.endswith("/fetch/"))
    assert json.loads(fetch_request.content) == {"wait": 15, "ref": "main"}
    assert json.loads(create_route.calls.last.request.content) == {
        "project": PROJECT_ID,
        "commit": COMMIT["identifier"],
        "step": "train",
        "environment": "cpu-small",
        "parameters": {"epochs": 3, "optimizer": "adam", "learning_rate": 0.05},
        "inputs": {"labels": ["datum://labels"], "dataset": ["s3://acme/data.csv"]},
        "title": "lr test",
    }
    assert result == {
        "dry_run": False,
        "request": {
            "project": "acme/churn",
            "commit": {
                "identifier": COMMIT["identifier"],
                "ref": "main",
                "committed": "2024-04-30T07:21:29Z",
                "fetched": "2026-12-07T18:12:54.234156Z",
            },
            "step": "train",
            "environment": "cpu-small",
            "parameters": {"epochs": 3, "optimizer": "adam", "learning_rate": 0.05},
            "inputs": {"labels": ["datum://labels"], "dataset": ["s3://acme/data.csv"]},
            "title": "lr test",
            "fetch": "Fetched the repository; new commits: 1.",
        },
        "execution": {
            "id": EXECUTION_ID,
            "reference": "#1",
            "status": "queued",
            "url": f"https://valohai.test/p/acme/churn/execution/{EXECUTION_ID}/",
        },
    }


async def test_dry_run_starts_nothing(server: ASGIServer, known_project: respx.MockRouter):
    create_route = known_project.post("executions/").respond(201, json=CREATED_EXECUTION)

    result = await call_start_execution(server, {**ARGUMENTS, "environment": "aws-gpu", "dry_run": True})

    assert not create_route.called
    assert result["dry_run"] is True
    assert result["execution"] is None
    assert result["request"]["environment"] == "aws-gpu"


async def test_invalid_request(server: ASGIServer, known_project: respx.MockRouter):
    """Every problem is reported at once, with what is valid, before anything starts."""
    create_route = known_project.post("executions/").respond(201, json=CREATED_EXECUTION)

    with pytest.raises(ToolError) as error:
        await call_start_execution(
            server,
            {
                "project": "acme/churn",
                "step": "train",
                "parameters": {"epochs": 1.5, "optimizer": "rmsprop", "lr": 0.1},
                "inputs": {"labels": " "},
                "environment": "gpu-xl",
            },
        )

    assert str(error.value) == (
        "Can't run step 'train':\n"
        "- Unknown environment 'gpu-xl'. Call list_environments for the slugs this project can use.\n"
        "- Parameter 'epochs' (integer): 1.5 isn't an integer.\n"
        "- Parameter 'optimizer' (string): 'rmsprop' isn't one of the choices: adam, sgd.\n"
        "- Unknown parameter 'lr'. The step's parameters are: epochs, learning_rate, optimizer.\n"
        "- Input 'labels' has no URL or an empty one: give URLs or datum URLs, or leave it out."
    )
    assert not create_route.called


async def test_step_environment_not_available(server: ASGIServer, valohai_api: respx.MockRouter):
    """The environment that valohai.yaml sets is checked as one given would be."""
    commit = copy.deepcopy(COMMIT)
    commit["config"][0]["step"]["environment"] = "retired-gpu"
    valohai_api.get("projects/acme/churn/").respond(json=PROJECT)
    valohai_api.get("environments/").respond(json=page(ENVIRONMENTS))
    valohai_api.post(f"projects/{PROJECT_ID}/fetch/").respond(201, json={"commits": []})
    valohai_api.get("commits/").respond(json=page([commit]))
    valohai_api.get(f"commits/{COMMIT['identifier']}/").respond(json=commit)

    with pytest.raises(ToolError, match=r"- The step's environment 'retired-gpu' in valohai\.yaml isn't one"):
        await call_start_execution(server, {**ARGUMENTS, "dry_run": True})


async def test_fetch_that_fails_to_answer(server: ASGIServer, known_project: respx.MockRouter):
    """A fetch that doesn't answer doesn't stop the start: the commits fetched before may be enough."""
    known_project.post(f"projects/{PROJECT_ID}/fetch/").mock(side_effect=httpx.ReadTimeout("timed out"))

    result = await call_start_execution(server, {**ARGUMENTS, "dry_run": True})

    assert result["request"]["fetch"] == (
        "Fetching failed, so using the commits fetched before: ReadTimeout('timed out')"
    )


async def test_unpushed_branch(server: ASGIServer, valohai_api: respx.MockRouter):
    valohai_api.get("projects/acme/churn/").respond(json=PROJECT)
    valohai_api.get("environments/").respond(json=page(ENVIRONMENTS))
    valohai_api.post(f"projects/{PROJECT_ID}/fetch/").respond(
        400, json=[{"message": "no refs matching ['wip'] were found", "code": "invalid"}]
    )
    valohai_api.get("commits/").respond(json=page([]))

    with pytest.raises(ToolError, match=r"^COMMIT_NOT_FOUND: Valohai has no branch 'wip' .* push them\.$"):
        await call_start_execution(server, {"project": "acme/churn", "step": "train", "branch": "wip"})


async def test_read_only_token(server: ASGIServer, known_project: respx.MockRouter):
    known_project.post("executions/").respond(
        403,
        json={
            "message": "This access token is read-only and may not be used to make changes.",
            "code": "token_read_only",
        },
    )

    with pytest.raises(ToolError, match=r"HTTP 403: .*\nThe Valohai token is read-only\. To make changes, sign in"):
        await call_start_execution(server, ARGUMENTS)


def event(time: str, message: str, stream: str = "stdout") -> dict:
    return {"stream": stream, "message": message, "time": f"2026-12-07T18:33:{time}"}


def events_page(events: list[dict], *, truncated: bool = False) -> dict:
    return {"total": len(events), "limit": 1000, "truncated": truncated, "events": events}


async def call_get_execution_logs(server: ASGIServer, arguments: dict) -> dict:
    async with server.client(headers={"Authorization": f"Bearer {VALID_TOKEN}"}) as client:
        result = await client.call_tool("get_execution_logs", arguments)
    return result.structured_content


async def test_follow_logs(server: ASGIServer, valohai_api: respx.MockRouter):
    """
    A counter in a project addresses the execution; the cursor then gives only the newer lines, also when lines
    share a time.
    """
    valohai_api.get("projects/acme/churn/").respond(json=PROJECT)
    started = [event("03.345000", "epoch 1"), event("04.492000", "setup done", "status"), event("04.492000", "epoch 2")]
    logs_route = valohai_api.get(f"executions/{PROJECT_ID}:2/events/").mock(
        side_effect=[
            respx.MockResponse(json=events_page(started)),
            respx.MockResponse(json=events_page([*started, event("04.492000", "epoch 3"), event("05.1", "epoch 4")])),
        ]
    )
    arguments = {"execution": "#2", "project": "acme/churn", "stream": "stdout"}

    first = await call_get_execution_logs(server, {**arguments, "tail": 1})
    second = await call_get_execution_logs(server, {**arguments, "since_cursor": first["next_cursor"]})

    assert dict(logs_route.calls.last.request.url.params) == {"limit": "1000"}
    assert first == {
        "lines": ["2026-12-07T18:33:04.492000 [stdout] epoch 2"],
        "next_cursor": "2026-12-07T18:33:04.492000|2",
        "more": False,
        "skipped": False,
    }
    assert second == {
        "lines": ["2026-12-07T18:33:04.492000 [stdout] epoch 3", "2026-12-07T18:33:05.1 [stdout] epoch 4"],
        "next_cursor": "2026-12-07T18:33:05.1|1",
        "more": False,
        "skipped": False,
    }


@pytest.mark.parametrize(
    ("since_cursor", "lines"),
    [
        pytest.param("2026-12-07T18:33:01.000000|1", ["epoch 9", "epoch 10"], id="after an earlier line"),
        pytest.param("0001-01-01T00:00:00|0", ["epoch 9", "epoch 10"], id="after a call that read no lines"),
        # epoch 10 may be the second line of 09 or a third, after one that was cut off
        pytest.param("2026-12-07T18:33:09.000000|1", ["epoch 10"], id="at the time of the first line read"),
    ],
)
async def test_logs_past_what_is_read(
    server: ASGIServer, valohai_api: respx.MockRouter, since_cursor: str, lines: list[str]
):
    """Lines after the cursor that may be older than what one call reads are reported as skipped."""
    valohai_api.get(f"executions/{EXECUTION_ID}/events/").respond(
        json=events_page([event("09.000000", "epoch 9"), event("09.000000", "epoch 10")], truncated=True)
    )

    result = await call_get_execution_logs(server, {"execution": EXECUTION_ID, "since_cursor": since_cursor})

    assert result == {
        "lines": [f"2026-12-07T18:33:09.000000 [stdout] {line}" for line in lines],
        "next_cursor": "2026-12-07T18:33:09.000000|2",
        "more": False,
        "skipped": True,
    }


STATS = {
    "time": 1796668413.0,
    "version": 2,
    "current": {
        "time": 1796668413.0,
        "cpu_usage": 1.0,  # busy CPUs
        "memory_usage_kb": 2097152,
        "memory_total_kb": 16777216,
        "num_cpus": 4,
        "num_gpus": 1,
        "gpu_usage": 0.636,
        "gpu_memory_usage_kb": 2396302,
        "gpu_memory_total_kb": 6685696,
    },
    "peak": {
        "time": 1796668413.0,
        "cpu_usage": 2.0,
        "memory_usage_kb": 4194304,
        "memory_total_kb": 16777216,
        "num_cpus": 4,
        "num_gpus": 1,
        "gpu_usage": 0.9,
        "gpu_memory_usage_kb": 3145728,
        "gpu_memory_total_kb": 6685696,
    },
}
EXECUTION_DETAIL = {
    "id": EXECUTION_ID,
    "counter": 3,
    "title": "lr test",
    "step": "train",
    "status": "started",
    "status_detail": None,
    "project": {"id": PROJECT_ID, "name": "churn", "owner": {"id": 7, "username": "acme"}},
    "urls": {"display": f"https://valohai.test/p/acme/churn/execution/{EXECUTION_ID}/"},
    "ctime": "2026-12-07T18:32:52.647641Z",
    "end_time": None,
    "duration": 12.0,
    "cumulative_metadata": {"epoch": 13, "loss": 2.82, "_time": 1796668412.5},
}
EXECUTION_HEADER = {
    "id": EXECUTION_ID,
    "reference": "#3",
    "project": "acme/churn",
    "step": "train",
    "title": "lr test",
    "status": "started",
    "status_detail": None,
    "url": f"https://valohai.test/p/acme/churn/execution/{EXECUTION_ID}/",
}


async def call_get_execution_status(server: ASGIServer, arguments: dict) -> dict:
    async with server.client(headers={"Authorization": f"Bearer {VALID_TOKEN}"}) as client:
        result = await client.call_tool("get_execution_status", arguments)
    return result.structured_content


def mock_status(valohai_api: respx.MockRouter, detail: dict) -> None:
    """The status's requests for the execution in `detail`, with no usage or log lines."""
    execution_id = detail["id"]
    valohai_api.get(f"executions/{execution_id}/").respond(json=detail)
    valohai_api.get(f"executions/{execution_id}/stats/").respond(HTTPStatus.NO_CONTENT)
    valohai_api.get(f"executions/{execution_id}/events/").respond(json=events_page([]))


async def test_execution_status(server: ASGIServer, valohai_api: respx.MockRouter):
    valohai_api.get(f"executions/{EXECUTION_ID}/").respond(json=EXECUTION_DETAIL)
    valohai_api.get(f"executions/{EXECUTION_ID}/stats/").respond(json={"stats": STATS})
    valohai_api.get(f"executions/{EXECUTION_ID}/events/").respond(
        json=events_page([event("04.492000", "epoch 13"), event("05.100000", "epoch 14")])
    )

    result = await call_get_execution_status(
        server, {"execution": EXECUTION_ID, "since_cursor": "2026-12-07T18:33:04.492000|1"}
    )

    assert result == {
        "execution": EXECUTION_HEADER,
        "finished": False,
        "created": "2026-12-07T18:32:52.647641Z",
        "ended": None,
        "duration_seconds": 12.0,
        "metrics": {"epoch": 13, "loss": 2.82},
        "metrics_omitted": 0,
        "usage": {
            "cpu_cores": {"current": 1.0, "peak": 2.0, "total": 4.0},
            "memory_mib": {"current": 2048.0, "peak": 4096.0, "total": 16384.0},
            "gpus": {"current": 0.64, "peak": 0.9, "total": 1.0},
            "gpu_memory_mib": {"current": 2340.1, "peak": 3072.0, "total": 6529.0},
        },
        "log": {
            "lines": ["2026-12-07T18:33:05.100000 [stdout] epoch 14"],
            "next_cursor": "2026-12-07T18:33:05.100000|1",
            "more": False,
            "skipped": False,
        },
    }


async def test_status_of_latest(server: ASGIServer, valohai_api: respx.MockRouter):
    """`latest` is the newest execution in any status, such as one still running."""
    mock_executions(valohai_api, [EXECUTION_DETAIL])
    mock_status(valohai_api, EXECUTION_DETAIL)

    result = await call_get_execution_status(server, {"execution": "latest"})

    assert result["execution"]["id"] == EXECUTION_ID


async def test_status_of_latest_of_step(server: ASGIServer, valohai_api: respx.MockRouter):
    """The step matches exactly, as in the report: train doesn't match train-large."""
    other_step = {**EXECUTION_DETAIL, "id": OTHER_EXECUTION_ID, "step": "train-large"}
    of_step = EXECUTION_DETAIL
    mock_executions(valohai_api, [other_step, of_step])
    # both can be read, so that a wrong pick shows in the result
    mock_status(valohai_api, other_step)
    mock_status(valohai_api, of_step)

    result = await call_get_execution_status(server, {"execution": "latest", "step": "train"})

    assert result["execution"]["id"] == EXECUTION_ID


async def test_status_refuses_latest_with_cursor(server: ASGIServer, valohai_api: respx.MockRouter):
    """
    A log cursor doesn't record its execution, so following "latest" could switch to a newer run.

    The run is followed by the ID the first call returned.
    """
    arguments = {"execution": "latest", "since_cursor": "2026-12-07T18:33:04.492000|1"}
    async with server.client(headers={"Authorization": f"Bearer {VALID_TOKEN}"}) as client:
        with pytest.raises(ToolError) as error:
            # any request to the API would fail as unmocked
            await client.call_tool("get_execution_status", arguments)

    message = str(error.value)
    assert "since_cursor" in message and "latest" in message, "Should say that the cursor doesn't go with latest"
    assert "ID" in message, "Should say to follow by the ID"


async def test_queued_execution_status(server: ASGIServer, valohai_api: respx.MockRouter):
    """Before it runs, an execution has no metadata, stats or log."""
    queued = {**EXECUTION_DETAIL, "status": "queued", "duration": None, "cumulative_metadata": None}
    mock_status(valohai_api, queued)

    result = await call_get_execution_status(server, {"execution": EXECUTION_ID})

    assert result["metrics"] == {}
    assert result["usage"] is None
    assert result["log"]["lines"] == []


FAILED_EXECUTION_DETAIL = {
    **EXECUTION_DETAIL,
    "status": "error",
    "end_time": "2026-12-07T18:35:29.979361Z",
    "duration": 20.3,
    "commit": {"identifier": "4c305af", "description": "", "public_url": None},
    "image": "python:3.14",
    "environment": {
        "name": "GPU",
        "description": "",
        "has_gpu": True,
        "gpu_spec": "1x T4",
        "spot": False,
    },
    "runtime_config": {},
    "command": "python train.py {parameters}",
    "interpolated_command": "python train.py --epochs=20",
    "parameters": {"epochs": 20},
    "inputs": [],
    "price": 0.12,
}


async def call_get_execution_report(server: ASGIServer, arguments: dict) -> dict:
    async with server.client(headers={"Authorization": f"Bearer {VALID_TOKEN}"}) as client:
        result = await client.call_tool("get_execution_report", arguments)
    return result.structured_content


def mock_report(valohai_api: respx.MockRouter, detail: dict) -> None:
    """The report's requests for the execution in `detail`, with no metrics, usage, log lines or outputs."""
    execution_id = detail["id"]
    valohai_api.get(f"executions/{execution_id}/").respond(json=detail)
    valohai_api.get(f"executions/{execution_id}/metadata/").respond(json=[])
    valohai_api.get(f"executions/{execution_id}/aggregate_stats/").respond(HTTPStatus.NO_CONTENT)
    valohai_api.get(f"executions/{execution_id}/events/").respond(json=events_page([]))
    valohai_api.get(f"executions/{execution_id}/outputs/").respond(json=[])


def mock_executions(valohai_api: respx.MockRouter, executions: list[dict]) -> None:
    """The executions list, newest first, from executions' details: the list gives the project's ID and the creator."""
    valohai_api.get("executions/").respond(
        json=page([{**execution, "project": PROJECT_ID, "creator_name": "alice"} for execution in executions])
    )


async def test_report_of_failed_execution(server: ASGIServer, valohai_api: respx.MockRouter):
    valohai_api.get(f"executions/{EXECUTION_ID}/").respond(json=FAILED_EXECUTION_DETAIL)
    valohai_api.get(f"executions/{EXECUTION_ID}/metadata/").respond(
        json=[{"epoch": 1, "loss": 4.0}, {"epoch": 13, "loss": 2.5}]
    )
    usage = {"num_cpus": 4, "memory_total_kb": 1048576, "num_gpus": 1}
    valohai_api.get(f"executions/{EXECUTION_ID}/aggregate_stats/").respond(
        json={
            "aggregate_stats": [
                {
                    "n_entries": 3,
                    "avg": {**usage, "cpu_usage": 3.2, "memory_usage_kb": 524288, "gpu_usage": 0.02},
                    "max": {**usage, "cpu_usage": 3.6, "memory_usage_kb": 786432, "gpu_usage": 0.05},
                },
                {
                    "n_entries": 1,
                    "avg": {**usage, "cpu_usage": 1.6, "memory_usage_kb": 262144, "gpu_usage": 0.1},
                    "max": {**usage, "cpu_usage": 2.0, "memory_usage_kb": 262144, "gpu_usage": 0.3},
                },
            ],
        }
    )
    valohai_api.get(f"executions/{EXECUTION_ID}/events/").respond(
        json=events_page([
            event("04.000000", "epoch 13"),
            event("05.000000", "RuntimeError: CUDA out of memory", "stderr"),
            event("05.100000", "container finished with return code 1", "status"),
        ])
    )
    valohai_api.get(f"executions/{EXECUTION_ID}/outputs/").respond(
        json=[{"id": "019a…", "name": "model.pt", "size": 1024, "url": "s3://acme/model.pt", "ctime": "…"}]
    )

    result = await call_get_execution_report(server, {"execution": EXECUTION_ID})

    assert result == {
        "execution": {**EXECUTION_HEADER, "status": "error"},
        "what_ran": {
            "commit": "4c305af",
            "commit_description": "",
            "commit_url": None,
            "image": "python:3.14",
            "environment": "GPU",
            "environment_gpu_spec": "1x T4",
            "environment_description": None,
            "environment_spot": False,
            "runtime_config": {},
            "command": "python train.py --epochs=20",
            "parameters": {"epochs": 20},
            "inputs": [],
        },
        "outcome": {
            "status": "error",
            "status_detail": None,
            "stderr_tail": ["2026-12-07T18:33:05.000000 [stderr] RuntimeError: CUDA out of memory"],
            "status_tail": ["2026-12-07T18:33:05.100000 [status] container finished with return code 1"],
        },
        "timing": {
            "created": "2026-12-07T18:32:52.647641Z",
            "ended": "2026-12-07T18:35:29.979361Z",
            "run_seconds": 20.3,
            "total_seconds": 157.3,
            "queued_seconds": 137.0,
        },
        "price_usd": 0.12,
        "metrics": {"epoch": {"final": 13, "min": 1, "max": 13}, "loss": {"final": 2.82, "min": 2.5, "max": 4.0}},
        "metrics_left_out": 0,
        "metrics_omitted": 0,
        "usage": {
            # weighted by the windows' sample counts: (3 * 3.2 + 1 * 1.6) / 4 = 2.8 busy CPUs
            "cpu_cores": {"average": 2.8, "peak": 3.6, "total": 4.0},
            "memory_mib": {"average": 448.0, "peak": 768.0, "total": 1024.0},
            "gpus": {"average": 0.04, "peak": 0.3, "total": 1.0},
            "gpu_memory_mib": None,
            "hints": [
                "The GPU was used 4.0 % on average: a CPU environment may do, at lower cost, or the code may not use "
                "the GPU.",
            ],
        },
        "outputs": [
            {"name": "model.pt", "size_bytes": 1024, "datum_url": "datum://019a…", "url": "s3://acme/model.pt"}
        ],
        "outputs_total": 1,
    }


async def test_report_of_latest(server: ASGIServer, valohai_api: respx.MockRouter):
    """`latest` is the newest finished execution: one still running has no report."""
    running = {**EXECUTION_DETAIL, "id": OTHER_EXECUTION_ID, "counter": 4}
    finished = FAILED_EXECUTION_DETAIL
    mock_executions(valohai_api, [running, finished])
    mock_report(valohai_api, finished)

    result = await call_get_execution_report(server, {"execution": "latest"})

    assert result["execution"]["id"] == EXECUTION_ID


async def test_report_of_latest_of_step(server: ASGIServer, valohai_api: respx.MockRouter):
    """
    The step matches exactly

    Verify that the match works even though the API's step filter matches by prefix.
    Our step, 'train', must not match another step called 'train-large'.
    """
    other_step = {**FAILED_EXECUTION_DETAIL, "id": OTHER_EXECUTION_ID, "step": "train-large"}
    of_step = FAILED_EXECUTION_DETAIL
    mock_executions(valohai_api, [other_step, of_step])
    # both can be reported on, so that a wrong pick shows in the result
    mock_report(valohai_api, other_step)
    mock_report(valohai_api, of_step)

    result = await call_get_execution_report(server, {"execution": "latest", "step": "train"})

    assert result["execution"]["id"] == EXECUTION_ID


async def test_report_refuses_step_without_latest(server: ASGIServer, valohai_api: respx.MockRouter):
    """A step argument is only accepted together with "latest"."""
    async with server.client(headers={"Authorization": f"Bearer {VALID_TOKEN}"}) as client:
        with pytest.raises(ToolError) as error:
            # any request to the API would fail as unmocked
            await client.call_tool("get_execution_report", {"execution": EXECUTION_ID, "step": "train"})

    message = str(error.value)
    assert "step" in message and "latest" in message, "Should say that step goes with latest"


@pytest.mark.parametrize(
    ("listed", "expected"),
    [
        pytest.param([], ['"train"'], id="none at all"),
        # three full pages of another step's runs: the search stops there
        pytest.param(
            [{**FAILED_EXECUTION_DETAIL, "step": "evaluate"}] * 20,
            ['"train"', "60", "explicitly"],
            id="none among those searched",
        ),
    ],
)
async def test_report_of_latest_without_match(
    server: ASGIServer, valohai_api: respx.MockRouter, listed: list[dict], expected: list[str]
):
    """
    When no finished execution of the step is found, the error names the step and how far the search went.

    The model can act on it: run the step first when it has never finished, or give the execution explicitly when the
    search stopped before reaching it.
    """
    mock_executions(valohai_api, listed)

    async with server.client(headers={"Authorization": f"Bearer {VALID_TOKEN}"}) as client:
        with pytest.raises(ToolError) as error:
            await client.call_tool("get_execution_report", {"execution": "latest", "step": "train"})

    message = str(error.value)
    assert all(part in message for part in expected), message


async def test_report_of_running_execution(server: ASGIServer, valohai_api: respx.MockRouter):
    valohai_api.get(f"executions/{EXECUTION_ID}/").respond(json=EXECUTION_DETAIL)

    with pytest.raises(ToolError, match=r"^NOT_FINISHED: Execution #3 is started, so there is no report yet\."):
        await call_get_execution_report(server, {"execution": EXECUTION_ID})


@pytest.mark.parametrize(
    ("tool", "arguments", "paths"),
    [
        pytest.param("get_execution_report", {"execution": EXECUTION_ID}, [f"executions/{EXECUTION_ID}/"], id="report"),
        # its requests run in parallel, and any can be the first to fail
        pytest.param(
            "get_execution_status",
            {"execution": EXECUTION_ID},
            [f"executions/{EXECUTION_ID}/{path}" for path in ["", "stats/", "events/"]],
            id="status",
        ),
        # named as the user gave it, not as <project ID>:2
        pytest.param(
            "get_execution_logs",
            {"execution": "#2", "project": "acme/churn"},
            [f"executions/{PROJECT_ID}:2/events/"],
            id="logs by counter",
        ),
    ],
)
async def test_read_unknown_execution(
    server: ASGIServer, valohai_api: respx.MockRouter, tool: str, arguments: dict, paths: list[str]
):
    """The API answers Not Found for a missing or inaccessible execution; the hint names the run tools' `project`."""
    valohai_api.get("projects/acme/churn/").respond(json=PROJECT)  # for the counter
    for path in paths:
        # from the local API
        valohai_api.get(path).respond(HTTPStatus.NOT_FOUND, json={"message": "Not found.", "code": "not_found"})

    async with server.client(headers={"Authorization": f"Bearer {VALID_TOKEN}"}) as client:
        with pytest.raises(ToolError) as error:
            await client.call_tool(tool, arguments)

    assert str(error.value) == (
        f"Execution \"{arguments['execution']}\" wasn't found, or you don't have access to it. "
        "Check the ID, URL or counter, and project for a counter."
    )


async def test_stop_refuses_latest(server: ASGIServer, valohai_api: respx.MockRouter):
    """An execution to stop must be the one the user confirmed, not whichever is newest when the call comes."""
    async with server.client(headers={"Authorization": f"Bearer {VALID_TOKEN}"}) as client:
        with pytest.raises(ToolError) as error:
            # any request to the API would fail as unmocked
            await client.call_tool("stop_execution", {"execution": "latest"})

    message = str(error.value)
    assert all(part in message for part in ["latest", "ID", "URL", "counter"]), "Should ask for another reference"
    assert "project" in message and "project_id" not in message, "Should name the run tools' project argument"


async def call_stop_execution(server: ASGIServer, arguments: dict) -> dict:
    async with server.client(headers={"Authorization": f"Bearer {VALID_TOKEN}"}) as client:
        result = await client.call_tool("stop_execution", arguments)
    return result.structured_content


async def test_stop_execution(server: ASGIServer, valohai_api: respx.MockRouter):
    stop_route = valohai_api.post(f"executions/{EXECUTION_ID}/stop/").respond(json={"message": "Stop signal sent"})
    valohai_api.get(f"executions/{EXECUTION_ID}/").respond(json={**EXECUTION_DETAIL, "status": "stopping"})

    result = await call_stop_execution(server, {"execution": EXECUTION_ID})

    assert json.loads(stop_route.calls.last.request.content) == {}
    assert result == {"execution": {**EXECUTION_HEADER, "status": "stopping"}, "message": "Stop signal sent"}


async def test_stop_ended_execution(server: ASGIServer, valohai_api: respx.MockRouter):
    valohai_api.post(f"executions/{EXECUTION_ID}/stop/").respond(
        412, json={"message": "Execution not in state to be stopped", "code": "invalid_operation"}
    )
    valohai_api.get(f"executions/{EXECUTION_ID}/").respond(json={**EXECUTION_DETAIL, "status": "complete"})

    result = await call_stop_execution(server, {"execution": EXECUTION_ID})

    assert result["message"] == "Not stopped: the execution is complete already."


async def test_stop_unknown_execution(server: ASGIServer, valohai_api: respx.MockRouter):
    valohai_api.post(f"executions/{EXECUTION_ID}/stop/").respond(
        # from the local API
        HTTPStatus.NOT_FOUND,
        json={"message": "Not found.", "code": "not_found"},
    )

    with pytest.raises(ToolError) as error:
        await call_stop_execution(server, {"execution": EXECUTION_ID})

    assert str(error.value) == (
        f"Execution \"{EXECUTION_ID}\" wasn't found, or you don't have access to it. "
        "Check the ID, URL or counter, and project for a counter."
    )
