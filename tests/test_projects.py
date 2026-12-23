import pytest
import respx
from fastmcp.exceptions import ToolError
from fastmcp.utilities.tests import ASGIServer

from tests.conftest import VALID_TOKEN
from valohai_mcp.tools.projects import normalize_git_url

CHURN = {
    "id": "0193f1c2-6a7e-7d10-9c44-2b8f5e1a7c03",
    "name": "churn",
    "owner": {"id": 7, "username": "acme"},
    "urls": {"display": "https://valohai.test/p/acme/churn/"},
}
CHURN_FORK = {
    "id": "0193f1c2-6a7e-7d10-9c44-2b8f5e1a7c04",
    "name": "churn",
    "owner": {"id": 1, "username": "alice"},
    "urls": {"display": "https://valohai.test/p/alice/churn/"},
}
REPOSITORIES = [
    {"id": 3, "name": "", "url": "git@github.com:acme/churn.git", "project": CHURN},
    {"id": 4, "name": "", "url": "https://github.com/Acme/churn", "project": CHURN_FORK},
    {"id": 5, "name": "", "url": "https://github.com/acme/other.git", "project": {**CHURN, "id": "other"}},
]


def page(results: list[dict], *, more: bool = False) -> dict:
    return {"next": "https://valohai.test/api/v0/…?offset=500" if more else None, "previous": None, "results": results}


@pytest.mark.parametrize(
    "url",
    [
        "git@github.com:acme/churn.git",
        "ssh://git@github.com:22/acme/churn.git",
        "https://github.com/acme/churn",
        "https://user@GitHub.com/acme/churn.git/",
        "https://github.com/acme/churn.GIT",
    ],
)
def test_normalize_git_url(url: str):
    assert normalize_git_url(url) == "github.com/acme/churn"


async def test_find_project_by_remote(server: ASGIServer, valohai_api: respx.MockRouter):
    """
    SSH and HTTPS remotes of one repository match, and every matching project is listed. The remote is sent as the
    `url` filter, and the URLs are compared here too, for Valohai versions that ignore the filter.
    """
    remote = "https://github.com/acme/churn.git"
    valohai_api.get("repositories/", params__contains={"url": remote}).respond(json=page(REPOSITORIES))

    async with server.client(headers={"Authorization": f"Bearer {VALID_TOKEN}"}) as client:
        result = await client.call_tool("find_project", {"git_remote_url": remote})

    assert result.structured_content == {
        "matches": [
            {
                "name": "acme/churn",
                "id": CHURN["id"],
                "owner": "acme",
                "url": "https://valohai.test/p/acme/churn/",
                "repositories": ["git@github.com:acme/churn.git"],
            },
            {
                "name": "alice/churn",
                "id": CHURN_FORK["id"],
                "owner": "alice",
                "url": "https://valohai.test/p/alice/churn/",
                "repositories": ["https://github.com/Acme/churn"],
            },
        ],
        "total": 2,
        "search_truncated": False,
    }


async def test_find_project_by_remote_and_name(server: ASGIServer, valohai_api: respx.MockRouter):
    valohai_api.get("repositories/").respond(json=page(REPOSITORIES))
    valohai_api.get("projects/").respond(json=page([CHURN_FORK]))

    async with server.client(headers={"Authorization": f"Bearer {VALID_TOKEN}"}) as client:
        result = await client.call_tool(
            "find_project", {"git_remote_url": "git@github.com:acme/churn.git", "name": "alice/churn"}
        )

    assert [m["name"] for m in result.structured_content["matches"]] == ["alice/churn"]


@pytest.mark.parametrize(("more", "advice"), [(False, "call suggest_project_settings"), (True, "Do not create one")])
async def test_project_not_found(server: ASGIServer, valohai_api: respx.MockRouter, more: bool, advice: str):
    valohai_api.get("repositories/").respond(json=page(REPOSITORIES, more=more))

    async with server.client(headers={"Authorization": f"Bearer {VALID_TOKEN}"}) as client:
        with pytest.raises(ToolError, match=rf"^PROJECT_NOT_FOUND: .* 'git@github.com:acme/new.git'.*{advice}"):
            await client.call_tool("find_project", {"git_remote_url": "git@github.com:acme/new.git"})


PROJECT = {
    **CHURN,
    "description": "",
    "repositories": [
        {"id": 3, "name": "", "url": "git@github.com:acme/churn.git", "ref": "master, main", "yaml_path": None},
    ],
}
COMMIT = {
    "identifier": "a41f0c2e9d5b7f3018c6e2d4a9b0c1d2e3f4a5b6",
    "ref": "main",
    "commit_time": "2026-11-30T08:12:44Z",
    "ctime": "2026-11-30T08:15:02Z",
    # as valohai-yaml serializes it: what a step doesn't define is left out
    "config": [
        {
            "step": {
                "name": "train",
                "image": "python:3.14",
                "command": "python train.py {parameters}",
                "environment": "aws-gpu",
                "parameters": [
                    {"name": "lr", "default": 0.01, "optional": False, "type": "float", "description": "Learning rate"},
                    {"name": "mode", "choices": ["a", "b"], "default": "a", "optional": False, "type": "string"},
                    {"name": "layers", "default": [1, 2], "multiple": "separate", "optional": False, "type": "integer"},
                    {"name": "verbose", "type": "flag"},
                ],
                "inputs": [{"name": "data", "default": "s3://acme/data.csv", "optional": False}],
            },
        },
        {"step": {"name": "evaluate", "image": "python:3.14", "command": "python eval.py"}},
        {"pipeline": {"name": "train-and-evaluate", "nodes": []}},
    ],
}


async def test_list_steps_of_newest_commit(server: ASGIServer, valohai_api: respx.MockRouter):
    """Without commit or branch: the project's newest commit from Git, not an ad hoc one, and its steps."""
    valohai_api.get("projects/acme/churn/").respond(json=PROJECT)
    commits_route = valohai_api.get("commits/").respond(json=page([COMMIT]))
    valohai_api.get(f"commits/{COMMIT['identifier']}/").respond(json=COMMIT)

    async with server.client(headers={"Authorization": f"Bearer {VALID_TOKEN}"}) as client:
        result = await client.call_tool("list_steps", {"project": "acme/churn"})

    assert dict(commits_route.calls.last.request.url.params) == {
        "project": CHURN["id"],
        "ordering": "-commit_time",
        "limit": "1",
        "adhoc": "false",
        "hidden": "false",
    }
    assert result.structured_content == {
        "project": "acme/churn",
        "commit": {
            "identifier": COMMIT["identifier"],
            "ref": "main",
            "committed": "2026-11-30T08:12:44Z",
            "fetched": "2026-11-30T08:15:02Z",
        },
        "steps": [
            {
                "name": "train",
                "image": "python:3.14",
                "environment": "aws-gpu",
                "parameters": [
                    {
                        "name": "lr",
                        "type": "float",
                        "default": 0.01,
                        "optional": False,
                        "multiple": False,
                        "choices": None,
                        "description": "Learning rate",
                    },
                    {
                        "name": "mode",
                        "type": "string",
                        "default": "a",
                        "optional": False,
                        "multiple": False,
                        "choices": ["a", "b"],
                        "description": None,
                    },
                    {
                        "name": "layers",
                        "type": "integer",
                        "default": [1, 2],
                        "optional": False,
                        "multiple": True,
                        "choices": None,
                        "description": None,
                    },
                    {
                        "name": "verbose",
                        "type": "flag",
                        "default": None,
                        "optional": True,
                        "multiple": False,
                        "choices": None,
                        "description": None,
                    },
                ],
                "parameters_omitted": 0,
                "inputs": [{"name": "data", "default": "s3://acme/data.csv", "optional": False, "description": None}],
                "inputs_omitted": 0,
            },
            {
                "name": "evaluate",
                "image": "python:3.14",
                "environment": None,
                "parameters": [],
                "parameters_omitted": 0,
                "inputs": [],
                "inputs_omitted": 0,
            },
        ],
        "steps_omitted": 0,
    }


async def test_list_steps_of_branch(server: ASGIServer, valohai_api: respx.MockRouter):
    valohai_api.get("projects/acme/churn/").respond(json=PROJECT)
    commits_route = valohai_api.get("commits/").respond(json=page([COMMIT]))
    valohai_api.get(f"commits/{COMMIT['identifier']}/").respond(json=COMMIT)

    async with server.client(headers={"Authorization": f"Bearer {VALID_TOKEN}"}) as client:
        await client.call_tool("list_steps", {"project": "acme/churn", "branch": "feature/lr"})

    assert dict(commits_route.calls.last.request.url.params) == {
        "project": CHURN["id"],
        "commit_ref": "feature/lr",
        "ordering": "-commit_time",
        "limit": "1",
    }


async def test_list_steps_of_unfetched_commit(server: ASGIServer, valohai_api: respx.MockRouter):
    valohai_api.get("projects/acme/churn/").respond(json=PROJECT)
    commits_route = valohai_api.get("commits/").respond(json=page([]))

    async with server.client(headers={"Authorization": f"Bearer {VALID_TOKEN}"}) as client:
        with pytest.raises(ToolError, match=r"^COMMIT_NOT_FOUND: Valohai has no commit '0badc0de' .* push them"):
            await client.call_tool("list_steps", {"project": "acme/churn", "commit": "0badc0de"})

    assert dict(commits_route.calls.last.request.url.params) == {
        "project": CHURN["id"],
        "identifier_prefix": "0badc0de",
        "limit": "2",
    }


async def test_list_environments(server: ASGIServer, valohai_api: respx.MockRouter):
    """The project's default environment first, whatever the API's order."""
    valohai_api.get("projects/acme/churn/").respond(json=PROJECT)
    environment = {
        "name": "CPU",
        "slug": "aws-cpu",
        "type": "vm",
        "description": "4 cores, 16GB memory",
        "gpu_spec": "",
        "has_gpu": False,
        "spot": False,
        "per_hour_price_usd": "0.19200",
        "is_default": False,
        "unfinished_job_count": 0,
    }
    gpu_environment = {
        **environment,
        "name": "GPU",
        "slug": "aws-gpu",
        "description": "",
        "gpu_spec": "1x T4",
        "has_gpu": True,
        "spot": True,
        "per_hour_price_usd": "0.52600",
        "is_default": True,
        "unfinished_job_count": 3,
    }
    environments_route = valohai_api.get("environments/").respond(
        json={"count": 2, "next": None, "previous": None, "results": [environment, gpu_environment]}
    )

    async with server.client(headers={"Authorization": f"Bearer {VALID_TOKEN}"}) as client:
        result = await client.call_tool("list_environments", {"project": "acme/churn"})

    assert dict(environments_route.calls.last.request.url.params) == {
        "project": CHURN["id"],
        "enabled": "true",
        "include": "is_default,unfinished_job_count",
        "limit": "200",
    }
    assert result.structured_content == {
        "project": "acme/churn",
        "environments": [
            {
                "slug": "aws-gpu",
                "name": "GPU",
                "default": True,
                "type": "vm",
                "gpu": "1x T4",
                "description": None,
                "spot": True,
                "price_per_hour_usd": 0.526,
                "unfinished_jobs": 3,
            },
            {
                "slug": "aws-cpu",
                "name": "CPU",
                "default": False,
                "type": "vm",
                "gpu": None,
                "description": "4 cores, 16GB memory",
                "spot": False,
                "price_per_hour_usd": 0.192,
                "unfinished_jobs": 0,
            },
        ],
        "total": 2,
    }
