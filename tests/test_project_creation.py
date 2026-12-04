import httpx
import pytest
import respx
from fastmcp.exceptions import ToolError
from fastmcp.utilities.tests import ASGIServer

from tests.test_projects import AUTH, PROJECT_A, PROJECT_B, REMOTE, SHA, project

SETTINGS = {
    "name": "trainer",
    "owner": "acme",
    "git_remote_url": REMOTE,
    "default_environment": PROJECT_B,
    "default_store": None,
    "default_branch": "main",
}
CREATE = {"settings": {**SETTINGS, "default_commit": SHA}, "confirmed": True, "dry_run": False}
PROJECT = {**project(PROJECT_A, "acme"), "repository": {"id": 7}}
HANDOFF = {
    "project_id": PROJECT_A,
    "display_url": PROJECT["urls"]["display"],
    "repository_settings_url": PROJECT["urls"]["display_repository"],
    "project_link_command": f"vh project link {PROJECT_A}",
}
ATTENTION = {**HANDOFF, "status": "created_needs_attention", "next": "check_repository"}


@pytest.fixture
def unlinked(valohai_api: respx.MockRouter) -> respx.MockRouter:
    valohai_api.get("repositories/", name="repositories").respond(json={"results": [], "next": None})
    return valohai_api


@pytest.mark.parametrize(
    ("remote", "stored", "error"),
    [
        (None, None, "pushed git remote"),
        ("https://user@github.com/Acme/Trainer", None, "credentials"),
        ("git@git.example.com:repos/trainer.git", None, "PROJECT_REMOTE_AMBIGUOUS"),
        ("ssh://alice@git.example.com/~/trainer.git", "ssh://git.example.com/~/trainer.git", "SEARCH_INCOMPLETE"),
        ("ssh://git.example.com/trainer", "ssh://git.example.com/trainer.git", "SEARCH_INCOMPLETE"),
    ],
)
async def test_create_refuses_unsafe_or_ambiguous_remote(
    token_server: ASGIServer, valohai_api: respx.MockRouter, remote: str | None, stored: str | None, error: str
):
    if stored:
        valohai_api.get("repositories/").respond(json={"results": [{"url": stored}], "next": None})
    async with token_server.client() as client:
        with pytest.raises(ToolError, match=error):
            await client.call_tool("create_project", {**CREATE, "settings": {**SETTINGS, "git_remote_url": remote}})
    assert all(call.request.method == "GET" for call in valohai_api.calls)


async def test_private_ssh_link_rejected_before_fetch(token_server: ASGIServer, unlinked: respx.MockRouter):
    settings = {**SETTINGS, "name": "pip apo", "git_remote_url": "alice@git.example.com:~/repos/trainer.git"}
    # Another SSH user's home repository is not a duplicate.
    unlinked["repositories"].respond(
        json={"results": [{"url": "ssh://bob@git.example.com/~/repos/trainer.git"}], "next": None}
    )
    unlinked.post("projects/", json={"name": "pip apo", "owner": "acme"}).respond(
        201, json={**PROJECT, "name": "pip-apo", "repository": None}
    )
    repo = {"project": PROJECT_A, "url": settings["git_remote_url"], "ref": "main", "yaml_path": "valohai.yaml"}
    unlinked.post("repositories/", json=repo).respond(
        400, json=[{"message": "private detail", "code": "private_key_required"}]
    )
    async with token_server.client() as client:
        result = (await client.call_tool("create_project", {**CREATE, "settings": settings})).structured_content
    assert result == {
        **ATTENTION,
        "settings": settings,
        "fetch_status": "not_started",
        "config_status": "unknown",
        "created_name": "pip-apo",
        "message": "Repository link: HTTP 400 (private_key_required). Configure remote access in repository settings, "
        "then fetch. Check any approved overrides; do not recreate the project.",
    }


@pytest.mark.parametrize(
    ("failure", "expected"),
    [
        (
            httpx.Response(
                400, json={"name": [{"code": "unique", "message": "private detail"}, {"code": "private_token"}]}
            ),
            "PROJECT_CREATE_REJECTED: HTTP 400 (unique). Choose a different project name",
        ),
        (
            httpx.Response(403, json={"code": "permission_denied"}),
            "PROJECT_CREATE_FORBIDDEN: HTTP 403 (permission_denied)",
        ),
        (httpx.ReadTimeout("private detail"), "PROJECT_CREATE_UNKNOWN: no confirmed response"),
    ],
)
async def test_create_errors(server: ASGIServer, unlinked: respx.MockRouter, failure, expected: str):
    unlinked.post("projects/").mock(side_effect=[failure])
    async with server.client(headers=AUTH) as client:
        with pytest.raises(ToolError) as exc:
            await client.call_tool("create_project", CREATE)
    assert expected in str(exc.value)
    assert "private" not in str(exc.value)
