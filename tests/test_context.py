from datetime import UTC, datetime

import httpx
import pytest
import respx
from fastmcp.exceptions import ToolError
from fastmcp.utilities.tests import ASGIServer

from tests.conftest import VALID_TOKEN
from valohai_mcp.tools import context

AS_OF = datetime(2026, 11, 30, 12, 0, tzinfo=UTC)
PROJECT_ID = "0193f1c2-6a7e-7d10-9c44-2b8f5e1a7c03"
PROJECT_URL = "https://valohai.test/p/acme/churn/"
PROJECT = {
    "id": PROJECT_ID,
    "name": "churn",
    "description": "Customer churn model",
    "owner": {"id": 7, "username": "acme"},
    "urls": {"display": PROJECT_URL},
    "ctime": "2025-03-01T09:00:00Z",
    "execution_summary": {"count": 41, "created_count": 0, "queued_count": 1, "started_count": 2, "complete_count": 38},
    "repositories": [{"id": 3, "name": "", "url": "git@github.com:acme/churn.git", "ref": "main", "yaml_path": None}],
}
COMMIT = {
    "identifier": "a41f0c2e9d5b7f3018c6e2d4a9b0c1d2e3f4a5b6",
    "ref": "main",
    "adhoc": False,
    "repository": 3,
    "commit_time": "2026-11-30T08:12:44Z",
    "ctime": "2026-11-30T08:15:02Z",
    "config": [
        {"step": {"name": "train", "image": "python:3.14"}},
        {"task": {"name": "lr-sweep", "step": "train"}},
        {"pipeline": {"name": "train-and-evaluate", "nodes": []}},
    ],
}
ENVIRONMENTS = [
    {"name": "CPU", "slug": "aws-cpu", "has_gpu": False, "is_default": False},
    {"name": "GPU", "slug": "aws-gpu", "has_gpu": True, "is_default": True},
]
STARTED_EXECUTION = {
    "id": "0198c2a4-13f2-7c9a-b1e7-4a6d0c3f8e22",
    "counter": 40,
    "title": "lr sweep 1/2",
    "step": "train",
    "status": "started",
    "creator_name": "ada",
    "ctime": "2026-11-30T11:48:00Z",
    "urls": {"display": "https://valohai.test/p/acme/churn/execution/0198c2a4-13f2-7c9a-b1e7-4a6d0c3f8e22/"},
}
STARTED_TASK = {
    "id": "0198c2a4-11d0-7a3e-8f21-6c0d9e4b7a15",
    "counter": 4,
    "title": "lr sweep",
    "status": "started",
    "creator_name": "ada",
    "ctime": "2026-11-30T11:48:00.500000Z",  # fractional seconds: newer than the execution, though not as a string
    "urls": {"display": "https://valohai.test/p/acme/churn/task/0198c2a4-11d0-7a3e-8f21-6c0d9e4b7a15/"},
}
ENDED_PIPELINE = {
    "id": "0198a3f2-6b18-7c9e-a4d7-2f5b8e0c1d63",
    "counter": 1,
    "title": "train-and-evaluate",
    "status": "complete",
    "creator": {"id": 2, "username": "ben"},
    "ctime": "2026-11-24T10:00:00Z",
    "urls": {"display": "https://valohai.test/p/acme/churn/pipeline/0198a3f2-6b18-7c9e-a4d7-2f5b8e0c1d63/"},
}


def page(results: list[dict], count: int | None = None) -> dict:
    return {"count": len(results) if count is None else count, "next": None, "previous": None, "results": results}


def by_status(unfinished: dict, ended: dict) -> respx.types.SideEffectTypes:
    """A list endpoint that answers the unfinished and the ended query."""

    def respond(request: httpx.Request) -> httpx.Response:
        statuses = request.url.params.get_list("status")
        return httpx.Response(200, json=ended if statuses == context.ENDED_STATUSES else unfinished)

    return respond


@pytest.fixture(autouse=True)
def fixed_time(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(context, "now", lambda: AS_OF)


async def call_get_context(server: ASGIServer, arguments: dict) -> dict:
    async with server.client(headers={"Authorization": f"Bearer {VALID_TOKEN}"}) as client:
        result = await client.call_tool("get_context", arguments)
    return result.structured_content


async def test_account_context(server: ASGIServer, valohai_api: respx.MockRouter):
    """Without a project: who and where the user is, and their projects, most recently used first."""
    projects_route = valohai_api.get("projects/").respond(
        json=page(
            [
                # the API sorts projects without executions first, and leaves out their last_execution_ctime
                {
                    **PROJECT,
                    "id": "0195a7d4-3e21-7b6c-8a90-4c1d7f2e5b38",
                    "name": "forecast",
                    "urls": {"display": "https://valohai.test/p/acme/forecast/"},
                    "running_execution_count": 0,
                    "queued_execution_count": 0,
                },
                {
                    **PROJECT,
                    "running_execution_count": 2,
                    "queued_execution_count": 1,
                    "last_execution_ctime": "2026-11-30T11:48:00Z",
                },
            ],
            count=5,
        ),
    )

    result = await call_get_context(server, {})

    assert dict(projects_route.calls.last.request.url.params) == {
        "include": "running_execution_count,queued_execution_count,last_execution_ctime",
        "ordering": "-last_execution_ctime",
        "limit": "100",
    }
    assert result == {
        "as_of": "2026-11-30T12:00:00+00:00",
        "where": {"host": "https://valohai.test", "user": "alice"},
        "projects": {
            "shown": 2,
            "total": 5,
            "items": [
                {
                    "name": "acme/churn",
                    "id": PROJECT_ID,
                    "url": PROJECT_URL,
                    "created": "2025-03-01T09:00:00Z",
                    "running_executions": 2,
                    "queued_executions": 1,
                    "last_execution": "2026-11-30T11:48:00Z",
                },
                {
                    "name": "acme/forecast",
                    "id": "0195a7d4-3e21-7b6c-8a90-4c1d7f2e5b38",
                    "url": "https://valohai.test/p/acme/forecast/",
                    "created": "2025-03-01T09:00:00Z",
                    "running_executions": 0,
                    "queued_executions": 0,
                    "last_execution": None,
                },
            ],
        },
    }


async def test_project_context(server: ASGIServer, valohai_api: respx.MockRouter):
    """With a project: its code, environments and activity, unfinished work of every kind merged newest first."""
    valohai_api.get("projects/acme/churn/").respond(json=PROJECT)
    # the commit list doesn't give the config, so the newest commit is fetched again
    valohai_api.get("commits/").respond(json=page([{k: v for k, v in COMMIT.items() if k != "config"}]))
    commit_route = valohai_api.get(f"commits/{COMMIT['identifier']}/").respond(json=COMMIT)
    valohai_api.get("environments/").respond(json=page(ENVIRONMENTS, count=14))
    executions_route = valohai_api.get("executions/").mock(
        side_effect=by_status(unfinished=page([STARTED_EXECUTION], count=3), ended=page([], count=38)),
    )
    valohai_api.get("tasks/").mock(side_effect=by_status(unfinished=page([STARTED_TASK]), ended=page([])))
    valohai_api.get("pipelines/").mock(side_effect=by_status(unfinished=page([]), ended=page([ENDED_PIPELINE])))

    result = await call_get_context(server, {"project": f"{PROJECT_URL}executions/"})

    assert dict(commit_route.calls.last.request.url.params) == {"project": PROJECT_ID, "include": "config"}
    assert [call.request.url.params.get_list("status") for call in executions_route.calls] in (
        [["incomplete"], ["complete", "error", "stopped"]],
        [["complete", "error", "stopped"], ["incomplete"]],
    )
    started_execution = {
        "reference": "#40",
        "id": STARTED_EXECUTION["id"],
        "title": "lr sweep 1/2",
        "step": "train",
        "status": "started",
        "creator": "ada",
        "age": "12 min",
        "url": STARTED_EXECUTION["urls"]["display"],
    }
    started_task = {
        "reference": "!4",
        "id": STARTED_TASK["id"],
        "title": "lr sweep",
        "status": "started",
        "creator": "ada",
        "age": "11 min",
        "url": STARTED_TASK["urls"]["display"],
    }
    ended_pipeline = {
        "reference": "=1",
        "id": ENDED_PIPELINE["id"],
        "title": "train-and-evaluate",
        "status": "complete",
        "creator": "ben",
        "age": "6 d",
        "url": ENDED_PIPELINE["urls"]["display"],
    }
    assert result == {
        "as_of": "2026-11-30T12:00:00+00:00",
        "where": {
            "host": "https://valohai.test",
            "user": "alice",
            "project": {
                "name": "acme/churn",
                "id": PROJECT_ID,
                "url": PROJECT_URL,
                "description": "Customer churn model",
            },
        },
        "code": {
            "commit": COMMIT["identifier"],
            "ref": "main",
            "adhoc": False,
            "repository": "git@github.com:acme/churn.git",
            "committed": "2026-11-30T08:12:44Z",
            "fetched": "2026-11-30T08:15:02Z",
            "defines": {
                "steps": {"shown": 1, "total": 1, "items": ["train"]},
                "tasks": {"shown": 1, "total": 1, "items": ["lr-sweep"]},
                "pipelines": {"shown": 1, "total": 1, "items": ["train-and-evaluate"]},
            },
        },
        "environments": {
            "shown": 2,
            "total": 14,
            "items": [
                {"name": "GPU", "slug": "aws-gpu", "has_gpu": True, "default": True},
                {"name": "CPU", "slug": "aws-cpu", "has_gpu": False, "default": False},
            ],
        },
        "activity": {
            "executions_by_status": {"total": 41, "queued": 1, "started": 2, "complete": 38},
            "unfinished": {"shown": 2, "total": 4, "items": [started_task, started_execution]},
            "newest_ended": {
                "executions": {"shown": 0, "total": 38, "items": []},
                "tasks": {"shown": 0, "total": 0, "items": []},
                "pipelines": {"shown": 1, "total": 1, "items": [ended_pipeline]},
            },
        },
    }


@pytest.mark.parametrize(
    "reference",
    [
        "tekoäly for winners/churn",
        "https://valohai.test/p/teko%C3%A4ly%20for%20winners/churn/execution/0198c2a4-13f2-7c9a-b1e7-4a6d0c3f8e22/",
    ],
)
async def test_project_found_in_list(server: ASGIServer, valohai_api: respx.MockRouter, reference: str):
    """The API finds owner/name only when both are letters, digits and hyphens; others are found in the list."""
    project = {**PROJECT, "owner": {"id": 7, "username": "tekoäly for winners"}}
    valohai_api.get(url__regex=r"projects/teko").respond(404, json={"detail": "Not found."})
    valohai_api.get("projects/").respond(json=page([project]))
    detail_route = valohai_api.get(f"projects/{PROJECT_ID}/").respond(json={**project, "description": "found"})
    for path in ("commits/", "environments/", "executions/", "tasks/", "pipelines/"):
        valohai_api.get(path).respond(json=page([]))

    result = await call_get_context(server, {"project": reference})

    assert detail_route.called
    assert result["where"]["project"]["name"] == "tekoäly for winners/churn"


@pytest.mark.parametrize(
    ("reference", "name"),
    [
        ("https://valohai.test/p/acme/churn/execution/0198c2a4-13f2-7c9a-b1e7-4a6d0c3f8e22/", "acme/churn"),
        ("https://valohai.test/p/acme/p/", "acme/p"),  # only the first /p/ starts the project
        ("/p/acme/churn/", "acme/churn"),
        ("acme/churn/", "acme/churn"),
        ("acme/p/", "acme/p"),  # an owner/name, not a URL
        ("churn", "churn"),
    ],
)
def test_project_name_or_id(reference: str, name: str):
    assert context.project_name_or_id(reference) == name


async def test_name_search_beyond_searched_projects(server: ASGIServer, valohai_api: respx.MockRouter):
    """A bare name can't be known to be unique when the user has more projects than are searched."""
    valohai_api.get("projects/").respond(
        json={**page([PROJECT]), "next": "https://valohai.test/api/v0/projects/?offset=200"}
    )

    with pytest.raises(ToolError) as error:
        await call_get_context(server, {"project": "churn"})

    assert str(error.value) == (
        "You have more than 200 projects, too many to find 'churn' by name alone. Give the project's owner/name, ID "
        "or URL."
    )


async def test_ambiguous_project_name(server: ASGIServer, valohai_api: respx.MockRouter):
    other = {**PROJECT, "id": "0195a7d4-3e21-7b6c-8a90-4c1d7f2e5b38", "owner": {"id": 1, "username": "alice"}}
    valohai_api.get("projects/").respond(json=page([PROJECT, other]))

    with pytest.raises(ToolError) as error:
        await call_get_context(server, {"project": "churn"})

    assert (
        str(error.value) == "More than one project is named 'churn': acme/churn, alice/churn. Give one as owner/name."
    )


async def test_unknown_project(server: ASGIServer, valohai_api: respx.MockRouter):
    valohai_api.get("projects/acme/nope/").respond(404, json={"detail": "Not found."})
    valohai_api.get("projects/").respond(json=page([PROJECT]))

    with pytest.raises(ToolError) as error:
        await call_get_context(server, {"project": "acme/nope"})

    assert str(error.value) == (
        "You have no project 'acme/nope'. Give its ID, owner/name or URL, or call get_context without a project to "
        "list your projects."
    )
