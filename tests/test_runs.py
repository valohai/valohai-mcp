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


async def test_queued_execution_status(server: ASGIServer, valohai_api: respx.MockRouter):
    """Before it runs, an execution has no metadata, stats or log."""
    queued = {**EXECUTION_DETAIL, "status": "queued", "duration": None, "cumulative_metadata": None}
    valohai_api.get(f"executions/{EXECUTION_ID}/").respond(json=queued)
    valohai_api.get(f"executions/{EXECUTION_ID}/stats/").respond(204)
    valohai_api.get(f"executions/{EXECUTION_ID}/events/").respond(json=events_page([]))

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


async def test_report_of_failed_execution(server: ASGIServer, valohai_api: respx.MockRouter):
    valohai_api.get(f"executions/{EXECUTION_ID}/").respond(json=FAILED_EXECUTION_DETAIL)
    valohai_api.get(f"executions/{EXECUTION_ID}/metadata/").respond(
        json=[{"epoch": 1, "loss": 4.0}, {"epoch": 13, "loss": 2.5}]
    )
    usage = {"num_cpus": 4, "memory_total_kb": 1048576, "num_gpus": 1}
    peak = {**usage, "cpu_usage": 3.6, "memory_usage_kb": 786432, "gpu_usage": 0.3}
    valohai_api.get(f"executions/{EXECUTION_ID}/stats/").respond(
        json={"stats": {"version": 2, "current": peak, "peak": peak}}
    )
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
            # the GPU's low average may only mean the run failed early, not that it needs no GPU
            "hints": [],
        },
        "outputs": [
            {"name": "model.pt", "size_bytes": 1024, "datum_url": "datum://019a…", "url": "s3://acme/model.pt"}
        ],
        "outputs_total": 1,
    }


async def test_report_peak_from_stats(server: ASGIServer, valohai_api: respx.MockRouter):
    """
    The peak and total come from stats/, the averages from the windows: a window is cut only once enough time has
    passed, so a spike in a run's last seconds can be in no window.
    """
    valohai_api.get(f"executions/{EXECUTION_ID}/").respond(json={**FAILED_EXECUTION_DETAIL, "status": "complete"})
    valohai_api.get(f"executions/{EXECUTION_ID}/metadata/").respond(json=[])
    valohai_api.get(f"executions/{EXECUTION_ID}/events/").respond(json=events_page([]))
    valohai_api.get(f"executions/{EXECUTION_ID}/outputs/").respond(json=[])
    # from a local Valohai's complete run, trimmed
    peak = {
        "cpu_usage": 1.643244921552436,
        "num_cpus": 12,
        "memory_usage_kb": 881652,
        "memory_total_kb": 8021992,
        "gpu_usage": 0.8996599128640328,
        "num_gpus": 1,
        "gpu_memory_usage_kb": 7851546,
        "gpu_memory_total_kb": 9167872,
    }
    valohai_api.get(f"executions/{EXECUTION_ID}/stats/").respond(
        json={"stats": {"version": 2, "current": peak, "peak": peak}}
    )
    window = {
        "n_entries": 4,
        "avg": {
            "cpu_usage": 1.127415689796935,
            # samples before the container starts count 1 CPU and no memory
            "num_cpus": 9.25,
            "memory_usage_kb": 447430,
            "memory_total_kb": 6016494,
            "gpu_usage": 0.8561140598092412,
            "num_gpus": 1,
            "gpu_memory_usage_kb": 5028061,
            "gpu_memory_total_kb": 9167872,
        },
        # cut before the memory spike in the run's last second
        "max": {**peak, "memory_usage_kb": 524288},
    }
    valohai_api.get(f"executions/{EXECUTION_ID}/aggregate_stats/").respond(json={"aggregate_stats": [window]})

    result = await call_get_execution_report(server, {"execution": EXECUTION_ID})

    usage = result["usage"]
    assert len(usage.pop("hints")) == 2, "Should report CPU and memory as under-used"
    assert usage == {
        "cpu_cores": {"average": 1.13, "peak": 1.64, "total": 12.0},
        "memory_mib": {"average": 436.9, "peak": 861.0, "total": 7834.0},
        "gpus": {"average": 0.86, "peak": 0.9, "total": 1.0},
        "gpu_memory_mib": {"average": 4910.2, "peak": 7667.5, "total": 8953.0},
    }


async def test_report_averages_over_all_windows(server: ASGIServer, valohai_api: respx.MockRouter):
    """A window has only the readings it had samples for, such as GPU readings that start after the container."""
    valohai_api.get(f"executions/{EXECUTION_ID}/").respond(json={**FAILED_EXECUTION_DETAIL, "status": "complete"})
    valohai_api.get(f"executions/{EXECUTION_ID}/metadata/").respond(json=[])
    valohai_api.get(f"executions/{EXECUTION_ID}/events/").respond(json=events_page([]))
    valohai_api.get(f"executions/{EXECUTION_ID}/outputs/").respond(json=[])
    peak = {
        "cpu_usage": 2.0,
        "num_cpus": 4,
        "memory_usage_kb": 786432,
        "memory_total_kb": 1048576,
        "gpu_usage": 0.9,
        "num_gpus": 1,
        "gpu_memory_usage_kb": 5242880,
        "gpu_memory_total_kb": 8388608,
    }
    valohai_api.get(f"executions/{EXECUTION_ID}/stats/").respond(
        json={"stats": {"version": 2, "current": peak, "peak": peak}}
    )
    windows = [
        {"n_entries": 3, "avg": {"cpu_usage": 1.0, "memory_usage_kb": 262144}},
        {
            "n_entries": 1,
            "avg": {
                "cpu_usage": 2.0,
                "memory_usage_kb": 786432,
                "gpu_usage": 0.85,
                "gpu_memory_usage_kb": 5028061,
            },
        },
    ]
    valohai_api.get(f"executions/{EXECUTION_ID}/aggregate_stats/").respond(json={"aggregate_stats": windows})

    result = await call_get_execution_report(server, {"execution": EXECUTION_ID})

    usage = result["usage"]
    usage.pop("hints")
    assert usage == {
        # weighted by the windows' sample counts: (3 * 1.0 + 1 * 2.0) / 4
        "cpu_cores": {"average": 1.25, "peak": 2.0, "total": 4.0},
        "memory_mib": {"average": 384.0, "peak": 768.0, "total": 1024.0},
        "gpus": {"average": 0.85, "peak": 0.9, "total": 1.0},
        "gpu_memory_mib": {"average": 4910.2, "peak": 5120.0, "total": 8192.0},
    }


async def test_report_peak_without_windows(server: ASGIServer, valohai_api: respx.MockRouter):
    """A run shorter than one window has a peak but no averages."""
    valohai_api.get(f"executions/{EXECUTION_ID}/").respond(json={**FAILED_EXECUTION_DETAIL, "status": "complete"})
    valohai_api.get(f"executions/{EXECUTION_ID}/metadata/").respond(json=[])
    valohai_api.get(f"executions/{EXECUTION_ID}/events/").respond(json=events_page([]))
    valohai_api.get(f"executions/{EXECUTION_ID}/outputs/").respond(json=[])
    peak = {"cpu_usage": 2.0, "num_cpus": 4, "memory_usage_kb": 786432, "memory_total_kb": 1048576}
    valohai_api.get(f"executions/{EXECUTION_ID}/stats/").respond(
        json={"stats": {"version": 2, "current": peak, "peak": peak}}
    )
    valohai_api.get(f"executions/{EXECUTION_ID}/aggregate_stats/").respond(HTTPStatus.NO_CONTENT)

    result = await call_get_execution_report(server, {"execution": EXECUTION_ID})

    assert result["usage"] == {
        "cpu_cores": {"average": None, "peak": 2.0, "total": 4.0},
        "memory_mib": {"average": None, "peak": 768.0, "total": 1024.0},
        "gpus": None,
        "gpu_memory_mib": None,
        "hints": [],
    }


async def test_report_without_stats(server: ASGIServer, valohai_api: respx.MockRouter):
    """An execution stopped before it ran, or run by a worker that records no stats, has no usage."""
    valohai_api.get(f"executions/{EXECUTION_ID}/").respond(json={**FAILED_EXECUTION_DETAIL, "status": "complete"})
    valohai_api.get(f"executions/{EXECUTION_ID}/metadata/").respond(json=[])
    valohai_api.get(f"executions/{EXECUTION_ID}/events/").respond(json=events_page([]))
    valohai_api.get(f"executions/{EXECUTION_ID}/outputs/").respond(json=[])
    valohai_api.get(f"executions/{EXECUTION_ID}/stats/").respond(HTTPStatus.NO_CONTENT)
    valohai_api.get(f"executions/{EXECUTION_ID}/aggregate_stats/").respond(HTTPStatus.NO_CONTENT)

    result = await call_get_execution_report(server, {"execution": EXECUTION_ID})

    assert result["usage"] is None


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
