import pytest
import respx
from fastmcp.exceptions import ToolError
from fastmcp.utilities.tests import ASGIServer

from tests.conftest import VALID_TOKEN

AUTH = {"Authorization": f"Bearer {VALID_TOKEN}"}
REMOTE = "https://github.com/Acme/Trainer"
PROJECT_A = "01a1c465-6093-fcd7-4b90-e6a6718273e0"
PROJECT_B = "01a1c489-5007-5aec-d38e-8f0d2d843605"
SHA = "1" * 40


def project(project_id: str, owner: str) -> dict:
    return {"id": project_id, "name": "trainer", "owner": {"username": owner}}


async def test_suggest_settings_prefers_repository_namespace(server: ASGIServer, valohai_api: respx.MockRouter):
    projects = [project("p1", "alice"), project("p2", "alice"), project("p3", "acme")]
    valohai_api.get("projects/", params={"ordering": "-ctime", "limit": 10, "no_count": 1}).respond(
        json={"results": projects}
    )
    valohai_api.get("projects/ownership_options/", params={"full": 1}).respond(
        json={
            "choices": [
                {"type": "organization", "organization_name": "acme", "name": "acme"},
                {"type": "user", "name": "alice"},
            ]
        }
    )
    for p in projects:
        namespace = "Acme" if p["id"] == "p3" else "other"
        valohai_api.get("repositories/", params__contains={"project": p["id"]}).respond(
            json={"results": [{"url": f"git@github.com:{namespace}/other.git"}]}
        )
        valohai_api.get(f"project-settings/{p['id']}/").respond(
            json={"default_environment": PROJECT_A, "default_store": None if p["id"] == "p3" else PROJECT_B}
        )
    valohai_api.get("projects/p3/collaborators/").respond(
        json={"collaborators": [{"username": "bob"}], "teams": [{"name": "ml"}]}
    )

    async with server.client(headers=AUTH) as client:
        result = await client.call_tool(
            "suggest_project_settings",
            {"git_remote_url": REMOTE, "default_branch": "main", "default_commit": SHA},
        )

    assert result.structured_content == {
        "settings": {
            "name": "Trainer",
            "owner": "acme",
            "git_remote_url": REMOTE,
            "default_environment": PROJECT_A,
            # The proposed owner's only sample inherits the store; other owners' custom store is not inferred.
            "default_store": None,
            "default_branch": "main",
            "default_commit": SHA,
        },
        "suggested_users": ["bob"],
        "suggested_teams": ["ml"],
        "sources": {
            "name": "Derived from the repository name.",
            "git_remote_url": "Provided Git remote.",
            "default_branch": "Remote default branch reported by the caller.",
            "default_commit": "Pushed HEAD commit reported by the caller.",
            "owner": "Owns 1 of 1 sampled projects with repositories under github.com/acme.",
            "default_environment": "Used by 3 of 3 readable settings from 3 recent projects.",
            "default_store": "Inherit the owner default: the majority store was not used by the proposed owner.",
            "collaborators": "Only users and teams present in a majority of 1 same-owner projects (1 readable). "
            "Review and add manually.",
        },
    }
    assert all(call.request.method == "GET" for call in valohai_api.calls)


@pytest.mark.parametrize(
    ("remote", "error"),
    [
        ("", "pushed, credential-free"),
        ("../trainer.git", "not a local path"),
        ("file:///tmp/trainer.git", "not a local path"),
        ("git+https://user@github.com/acme/trainer.git", "contains credentials"),
        ("https://user:secret@github.com/acme/trainer.git", "contains credentials"),
        ("https://github.com/acme/trainer.git?token=secret", "query or fragment"),
        ("https://github.com/acme/trainer.git#main", "query or fragment"),
    ],
)
async def test_suggest_settings_rejects_unsafe_remote(
    token_server: ASGIServer, valohai_api: respx.MockRouter, remote: str, error: str
):
    async with token_server.client() as client:
        with pytest.raises(ToolError, match=error):
            await client.call_tool("suggest_project_settings", {"git_remote_url": remote})
    assert not valohai_api.calls


@pytest.mark.parametrize(
    ("choices", "owner", "reason"),
    [
        (["acme/ml"], "acme/ml", "Only available creation owner; inherit its defaults."),
        (
            ["acme/ml", "acme/data"],
            None,
            "No unique eligible owner. Ask which available personal, organization or team owner to use.",
        ),
    ],
)
async def test_suggest_settings_without_project_history_or_personal_owner(
    token_server: ASGIServer,
    valohai_api: respx.MockRouter,
    choices: list[str],
    owner: str | None,
    reason: str,
):
    valohai_api.get("projects/").respond(json={"results": []})
    valohai_api.get("projects/ownership_options/", params={"full": 1}).respond(
        json={"choices": [{"type": "team", "name": team} for team in choices]}
    )

    async with token_server.client() as client:
        result = await client.call_tool("suggest_project_settings", {"git_remote_url": REMOTE, "name": "demo"})

    assert result.structured_content == {
        "settings": {
            "name": "demo",
            "owner": owner,
            "git_remote_url": REMOTE,
            "default_environment": None,
            "default_store": None,
        },
        "suggested_users": [],
        "suggested_teams": [],
        "sources": {
            "name": "Provided by caller.",
            "git_remote_url": "Provided Git remote.",
            "owner": reason,
            "default_environment": "No project history; inherit the owner default.",
            "default_store": "No project history; inherit the owner default.",
            "collaborators": "No same-owner project history; add collaborators manually.",
        },
    }
