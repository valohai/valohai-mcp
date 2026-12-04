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
    url = f"https://valohai.test/p/{owner}/trainer/"
    return {
        "id": project_id,
        "name": "trainer",
        "owner": {"username": owner},
        "urls": {"display": url, "display_repository": url + "settings/repository/"},
    }


async def test_find_project_normalizes_deduplicates_and_returns_ambiguous_matches(
    server: ASGIServer, valohai_api: respx.MockRouter
):
    acme, alice = project(PROJECT_A, "acme"), project(PROJECT_B, "alice")
    valohai_api.get("repositories/").respond(
        json={
            "next": None,
            "results": [
                {"project": acme, "url": "git+ssh://git@github.com/Acme/Trainer.git"},
                {"project": acme, "url": REMOTE},
                {"project": alice, "url": "git+https://user:ignored@github.com/Acme/Trainer.git"},
            ],
        }
    )
    async with server.client(headers=AUTH) as client:
        result = await client.call_tool(
            "find_project", {"git_remote_url": "git@GITHUB.com:acme/trainer.git", "name": "a-different-name"}
        )
        assert result.structured_content == {
            "result": [
                {
                    "id": p["id"],
                    "owner": p["owner"]["username"],
                    "name": "trainer",
                    "web_url": p["urls"]["display"],
                    "repository_settings_url": p["urls"]["display_repository"],
                }
                for p in [acme, alice]
            ]
        }


async def test_find_project_reads_pages_and_reports_truncated_candidates(
    server: ASGIServer, valohai_api: respx.MockRouter
):
    linked, other = project(PROJECT_A, "acme"), project(PROJECT_B, "other")
    for offset, row, following in [(0, linked, "more"), (1, other, None)]:
        valohai_api.get("projects/", params__contains={"offset": offset}).respond(
            json={"next": following, "results": [row]}
        )
    valohai_api.get("repositories/").respond(json={"next": "more", "results": [{"project": linked, "url": REMOTE}]})
    async with server.client(headers=AUTH) as client:
        result = await client.call_tool("find_project", {"name": "trainer"})
        assert [match["id"] for match in result.structured_content["result"]] == [PROJECT_A, PROJECT_B]
        with pytest.raises(ToolError) as exc:
            await client.call_tool("find_project", {"git_remote_url": REMOTE})
    message = str(exc.value)
    assert "PROJECT_SEARCH_INCOMPLETE" in message
    assert f"acme/trainer ({PROJECT_A})" in message


async def test_find_project_only_blocks_on_another_possible_project(server: ASGIServer, valohai_api: respx.MockRouter):
    remote = "ssh://git@git.example.com/team/trainer.git"
    exact = {"project": project(PROJECT_A, "acme"), "url": remote}
    alias = {"url": "git@git.example.com:team/trainer.git", "project": {"id": PROJECT_A}}
    repos = valohai_api.get("repositories/").respond(json={"results": [exact, alias], "next": None})
    async with server.client(headers=AUTH) as client:
        result = await client.call_tool("find_project", {"git_remote_url": remote})
        assert [match["id"] for match in result.structured_content["result"]] == [PROJECT_A]

        repos.respond(json={"results": [{**alias, "project": {"id": PROJECT_B}}, exact], "next": None})
        with pytest.raises(ToolError, match=rf"PROJECT_SEARCH_INCOMPLETE:.*{PROJECT_A}"):
            await client.call_tool("find_project", {"git_remote_url": remote})


async def test_suggest_settings_prefers_repository_namespace(server: ASGIServer, valohai_api: respx.MockRouter):
    projects = [project("p1", "alice"), project("p2", "alice"), project("p3", "acme")]
    valohai_api.get("projects/", params={"ordering": "-ctime", "limit": 10, "no_count": 1}).respond(
        json={"results": projects}
    )
    valohai_api.get("projects/ownership_options/").respond(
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
        "owner_count": 1,
        "sampled_projects": 3,
        "suggested_users": ["bob"],
        "suggested_teams": ["ml"],
        "sources": {
            "name": "Derived from the repository name.",
            "owner": "Owns 1 of 1 sampled projects with repositories under github.com/acme.",
            "git_remote_url": "Provided Git remote.",
            "default_branch": "Remote default branch reported by the caller.",
            "default_commit": "Pushed HEAD commit reported by the caller.",
            "default_environment": "Used by 3 of 3 readable settings from 3 recent projects.",
            "default_store": "Inherit the owner default: the majority store was not used by the proposed owner.",
            "collaborators": "Only users and teams present in a majority of 1 same-owner projects (1 readable). Review and add manually.",
            "environment_variables": "Set names and values manually: the proposal does not request or copy project environment variables.",
        },
    }


@pytest.mark.parametrize(("choices", "owner"), [(["acme/ml"], "acme/ml"), (["acme/ml", "acme/data"], None)])
async def test_unlinked_remote_proposal_requires_approval_to_write(
    server: ASGIServer, valohai_api: respx.MockRouter, choices: list[str], owner: str | None
):
    valohai_api.get("projects/").respond(json={"results": []})
    valohai_api.get("projects/ownership_options/", params={"full": 1}).respond(
        json={"choices": [{"type": "team", "name": team} for team in choices]}
    )
    valohai_api.get("repositories/").respond(json={"results": [], "next": None})
    async with server.client(headers=AUTH) as client:
        with pytest.raises(ToolError, match="PROJECT_NOT_FOUND"):
            await client.call_tool("find_project", {"git_remote_url": REMOTE})
        proposal = (await client.call_tool("suggest_project_settings", {"git_remote_url": REMOTE})).structured_content
        assert proposal["settings"]["owner"] == owner
        edited = {**proposal["settings"], "owner": "acme/ml", "name": "trainer-demo"}
        preview = await client.call_tool("create_project", {"settings": edited})
        with pytest.raises(ToolError, match="NOT_CONFIRMED"):
            await client.call_tool("create_project", {"settings": edited, "dry_run": False})
    assert all(call.request.method == "GET" for call in valohai_api.calls)
    assert preview.structured_content == {
        "status": "planned",
        "settings": edited,
        "next": "confirm",
        "message": "Would create the project, link the remote, apply the selected defaults and fetch. No changes made.",
    }
