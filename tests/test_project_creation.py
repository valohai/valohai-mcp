import asyncio

import httpx
import pytest
import respx
from fastmcp.exceptions import ToolError
from fastmcp.utilities.tests import ASGIServer

from tests.conftest import VALID_TOKEN
from tests.test_projects import AUTH, PROJECT_A, PROJECT_B, REMOTE, SHA, project
from valohai_mcp.tools import project_creation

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
FETCH = f"projects/{PROJECT_A}/fetch/"
COMMITS = {"project": PROJECT_A, "repository": 7, "commit_ref": "main", "limit": 2}


@pytest.fixture
def unlinked(valohai_api: respx.MockRouter) -> respx.MockRouter:
    valohai_api.get("repositories/", name="repositories").respond(json={"results": [], "next": None})
    return valohai_api


@pytest.fixture
def linked(unlinked: respx.MockRouter) -> respx.MockRouter:
    unlinked.post(
        "projects/",
        json={"name": "trainer", "owner": "acme"},
        headers={"Authorization": f"Token {VALID_TOKEN}"},
        name="create",
    ).respond(201, json=PROJECT)
    repo = {"url": REMOTE, "ref": "main", "yaml_path": "valohai.yaml"}
    unlinked.patch("repositories/7/", json=repo, name="link").respond(json={"id": 7})
    unlinked.patch(f"project-settings/{PROJECT_A}/", json={"default_environment": PROJECT_B}, name="defaults").respond(
        json={}
    )
    return unlinked


@pytest.mark.parametrize(
    ("remote", "stored", "error"),
    [
        (None, None, "pushed git remote"),
        ("https://user@github.com/Acme/Trainer", None, "credentials"),
        ("git@git.example.com:repos/trainer.git", None, "PROJECT_REMOTE_AMBIGUOUS"),
        ("ssh://alice@git.example.com/~/trainer.git", "ssh://git.example.com/~/trainer.git", "SEARCH_INCOMPLETE"),
        ("ssh://alice@git.example.com/~/trainer", "ssh://git.example.com/~/trainer.git", "SEARCH_INCOMPLETE"),
        ("ssh://git.example.com/trainer", "ssh://git.example.com/trainer.git", "SEARCH_INCOMPLETE"),
    ],
)
async def test_create_refuses_unsafe_or_ambiguous_remote(
    token_server: ASGIServer, valohai_api: respx.MockRouter, remote: str | None, stored: str | None, error: str
):
    if stored:
        valohai_api.get("repositories/").respond(
            json={"results": [{"project": {"id": PROJECT_A}, "url": stored}], "next": None}
        )
    async with token_server.client() as client:
        with pytest.raises(ToolError, match=error):
            await client.call_tool("create_project", {**CREATE, "settings": {**SETTINGS, "git_remote_url": remote}})
    assert all(call.request.method == "GET" for call in valohai_api.calls)


@pytest.mark.parametrize("overrides_applied", [True, False])
async def test_oauth_create_verifies_supplied_commit_from_project_scoped_detail(
    server: ASGIServer, linked: respx.MockRouter, overrides_applied: bool
):
    if not overrides_applied:
        linked["defaults"].respond(403, json={"code": "permission_denied"})
    # Repository setup can already have started a fetch; poll it instead.
    linked.post(FETCH, json={"repository": 7, "wait": 20}).respond(409, json={"fetch_id": PROJECT_B})
    linked.get(f"repository-fetches/{PROJECT_B}/").respond(json={"status": "complete", "errors": []})
    # No commits/ list route: a long branch history must not be used to pick a revision.
    linked.get(f"commits/{SHA}/", params={"project": PROJECT_A, "include": "config"}).respond(
        json={"repository": 7, "has_config": True, "config": [{"step": {"name": "train"}}], "ref_names": ["main"]}
    )
    async with server.client(headers=AUTH) as client:
        result = await client.call_tool("create_project", CREATE)
    assert linked["defaults"].called
    assert result.structured_content == {
        **HANDOFF,
        "settings": CREATE["settings"],
        "status": "created" if overrides_applied else "created_needs_attention",
        "next": "list_steps" if overrides_applied else "check_settings",
        "fetch_status": "complete",
        "config_status": "verified",
        "commit": SHA,
        "message": "Configuration found on main."
        + (
            ""
            if overrides_applied
            else " Approved defaults: HTTP 403 (permission_denied). Check project settings before running."
        ),
    }


@pytest.mark.parametrize(
    ("branch_heads", "refs", "expected"),
    [
        (None, ["release"], ("unknown", "verify_revision", None)),
        ([SHA, "2" * 40], None, ("unknown", "verify_revision", None)),
        ([SHA], ["main"], ("no_steps", "check_configuration", SHA)),
    ],
)
async def test_unrunnable_revision_keeps_project(
    token_server: ASGIServer, linked: respx.MockRouter, branch_heads, refs, expected
):
    settings = CREATE["settings"] if branch_heads is None else SETTINGS
    linked.post(FETCH).respond(json={"errors": []})
    if branch_heads is not None:
        linked.get("commits/", params__contains=COMMITS).respond(
            json={"results": [{"identifier": sha} for sha in branch_heads]}
        )
    if refs:
        linked.get(f"commits/{SHA}/", params={"project": PROJECT_A, "include": "config"}).respond(
            json={"repository": 7, "has_config": True, "config": [{"pipeline": {"name": "build"}}], "ref_names": refs}
        )
    async with token_server.client() as client:
        result = (await client.call_tool("create_project", {**CREATE, "settings": settings})).structured_content
    assert result["project_id"] == PROJECT_A
    assert result["status"] == "created_needs_attention"
    assert result["fetch_status"] == "complete"
    assert (result["config_status"], result["next"], result.get("commit")) == expected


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


async def test_concurrent_confirmed_creates_use_one_remote_lock(
    token_server: ASGIServer, linked: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    linking, second_entered = asyncio.Event(), asyncio.Event()
    validated = project_creation._validated

    def observe_validation(settings):
        if settings["name"] == "other":
            second_entered.set()
        return validated(settings)

    async def finish_link(request):
        linking.set()
        await second_entered.wait()
        return httpx.Response(200, json={"id": 7})

    def repositories(request):
        rows = [{"project": PROJECT, "url": REMOTE}] if linked["link"].call_count else []
        return httpx.Response(200, json={"next": "more" if rows else None, "results": rows})

    monkeypatch.setattr(project_creation, "_validated", observe_validation)
    linked["repositories"].mock(side_effect=repositories)
    linked["link"].mock(side_effect=finish_link)
    linked.post(FETCH).respond(202, json={"id": PROJECT_B})
    linked.get(f"repository-fetches/{PROJECT_B}/").respond(json={"status": "running"})
    second = {**CREATE, "settings": {**SETTINGS, "name": "other"}}
    async with (
        token_server.client() as first_client,
        token_server.client() as second_client,
        asyncio.timeout(5),
        asyncio.TaskGroup() as group,
    ):
        first = group.create_task(first_client.call_tool("create_project", CREATE))
        await linking.wait()
        with pytest.raises(ToolError, match="PROJECT_REMOTE_EXISTS"):
            await second_client.call_tool("create_project", second)
    result = first.result().structured_content
    assert (result["project_id"], result["fetch_status"], result["next"]) == (PROJECT_A, "pending", "check_repository")
    assert linked["create"].call_count == linked["link"].call_count == 1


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
