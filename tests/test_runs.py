import copy
import json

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
