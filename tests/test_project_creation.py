import asyncio

import httpx
import pytest
import respx
from fastmcp.exceptions import ToolError
from fastmcp.utilities.tests import ASGIServer

from tests.conftest import VALID_TOKEN
from tests.test_projects import CHURN, COMMIT, page

REMOTE = "git@gitlab.example.com:acme/churn.git"
HTTPS = "https://gitlab.example.com/acme/churn"
PROJECT_ID = CHURN["id"]
SHA = "b" * 40
SETTINGS = {
    "name": "churn",
    "owner": "acme",
    "git_remote_url": REMOTE,
    "default_branch": "main",
    "default_commit": SHA,
    "default_environment": None,
    "default_store": None,
}
CREATE = {"settings": SETTINGS, "confirmed": True, "dry_run": False}
LINK = {"url": REMOTE, "ref": "main", "yaml_path": "valohai.yaml"}
HANDOFF = {
    "project_id": PROJECT_ID,
    "display_url": CHURN["urls"]["display"],
    "repository_settings_url": CHURN["urls"]["display"] + "settings/repository/",
    "project_link_command": f"vh project link {PROJECT_ID}",
}
FETCH = f"projects/{PROJECT_ID}/fetch/"


@pytest.fixture
def unlinked(valohai_api: respx.MockRouter) -> respx.MockRouter:
    valohai_api.get("repositories/", name="repos").respond(json=page([]))
    valohai_api.post(
        "projects/",
        json={"name": "churn", "owner": "acme"},
        headers={"Authorization": f"Token {VALID_TOKEN}"},
        name="create",
    ).respond(201, json={**CHURN, "repository": {"id": 7}})
    valohai_api.patch("repositories/7/", json=LINK, name="link").respond(json={"id": 7})
    return valohai_api


async def test_creation_requires_confirmation_and_a_complete_remote_miss(
    token_server: ASGIServer, unlinked: respx.MockRouter
):
    async with token_server.client() as client:
        preview = await client.call_tool("create_project", {"settings": SETTINGS})
        assert preview.structured_content == {
            "next": "confirm",
            "message": "No changes made. Confirm the settings before creating the project.",
        }
        with pytest.raises(ToolError, match="ask the user to confirm"):
            await client.call_tool("create_project", {**CREATE, "confirmed": False})
        unlinked["repos"].respond(json=page([], more=True))
        with pytest.raises(ToolError, match="PROJECT_SEARCH_INCOMPLETE"):
            await client.call_tool("create_project", CREATE)
        unlinked["repos"].respond(json=page([{"url": HTTPS, "project": CHURN}], more=True))
        with pytest.raises(ToolError, match="PROJECT_REMOTE_EXISTS"):
            await client.call_tool("create_project", {**CREATE, "settings": {**SETTINGS, "name": "different"}})
    assert all(call.request.method == "GET" for call in unlinked.calls)


@pytest.mark.parametrize("has_config", [False, True])
async def test_create_and_rediscover_by_remote(server: ASGIServer, unlinked: respx.MockRouter, has_config: bool):
    default_store = "c34f43da-31a6-4385-b589-0e31918b51c4"
    defaults = unlinked.patch(f"project-settings/{PROJECT_ID}/", json={"default_store": default_store}).respond(json={})
    unlinked.post(FETCH, json={"repository": 7, "wait": 15}).respond(409, json={"fetch_id": PROJECT_ID})
    unlinked.get(f"repository-fetches/{PROJECT_ID}/").respond(json={"status": "complete", "errors": []})
    unlinked.get(f"commits/{SHA}/", params={"project": PROJECT_ID, "include": "config"}).respond(
        json={
            "repository": 7,
            "ref_names": ["main"],
            "has_config": has_config,
            "config": [{"step": {"name": "train"}}] if has_config else [],
        }
    )
    async with server.client(headers={"Authorization": f"Bearer {VALID_TOKEN}"}) as client:
        created = await client.call_tool(
            "create_project", {**CREATE, "settings": {**SETTINGS, "default_store": default_store}}
        )
        assert created.structured_content == {
            **HANDOFF,
            "fetch_status": "complete",
            "next": "list_steps",
            "default_commit": SHA,
            "message": ("Found runnable steps" if has_config else "No usable valohai.yaml")
            + " on the default branch (main). To continue a run, list steps using this project ID and the originally requested branch or commit.",
        }
        # The original run targets a different pushed branch, even when main has no steps.
        experiment = {**COMMIT, "ref": "experiment"}
        unlinked.get(f"projects/{PROJECT_ID}/").respond(json=CHURN)
        unlinked.get("commits/", params__contains={"project": PROJECT_ID, "commit_ref": "experiment"}).respond(
            json=page([experiment])
        )
        unlinked.get(f"commits/{experiment['identifier']}/").respond(json=experiment)
        steps = await client.call_tool(
            created.structured_content["next"],
            {"project": created.structured_content["project_id"], "branch": "experiment"},
        )
        assert steps.structured_content["commit"]["identifier"] == experiment["identifier"] != SHA
        assert unlinked["create"].called and unlinked["link"].called and defaults.called
        unlinked["repos"].respond(json=page([{"project": CHURN, "url": REMOTE}]))
        found = await client.call_tool("find_project", {"git_remote_url": HTTPS})
        assert [p["id"] for p in found.structured_content["matches"]] == [PROJECT_ID]


@pytest.mark.parametrize(
    ("status", "message"),
    [(400, "A project with this name already exists."), (403, "Personal projects are forbidden by acme.")],
)
async def test_create_preserves_api_rejection(
    token_server: ASGIServer, unlinked: respx.MockRouter, status: int, message: str
):
    unlinked["create"].respond(status, json={"message": message})
    async with token_server.client() as client:
        with pytest.raises(ToolError) as exc:
            await client.call_tool("create_project", CREATE)
    assert message in str(exc.value)
    assert not unlinked["link"].called


@pytest.mark.parametrize("default_store", [None, "c34f43da-31a6-4385-b589-0e31918b51c4"])
async def test_invalid_remote_keeps_created_project(
    token_server: ASGIServer, unlinked: respx.MockRouter, default_store: str | None
):
    remote = "gitlab.example.com:acme/churn.git"
    unlinked["create"].respond(201, json={**CHURN, "repository": None})
    unlinked.post("repositories/", json={"project": PROJECT_ID, **LINK, "url": remote}).respond(
        400, json={"url": ["SSH remote requires a username."]}
    )
    async with token_server.client() as client:
        result = await client.call_tool(
            "create_project",
            {**CREATE, "settings": {**SETTINGS, "git_remote_url": remote, "default_store": default_store}},
        )
    assert result.structured_content == {
        **HANDOFF,
        "fetch_status": "not_started",
        "next": "check_repository",
        "message": 'Check repository settings on the created project; do not recreate it. Valohai API request POST repositories/ failed with HTTP 400: {"url":["SSH remote requires a username."]}'
        + (
            " Approved settings not applied: default_store. Apply them in project settings before running."
            if default_store
            else ""
        ),
    }


@pytest.mark.parametrize("fetch_failed", [True, False])
async def test_fetch_or_revision_error_keeps_diagnostic(
    token_server: ASGIServer, unlinked: respx.MockRouter, fetch_failed: bool
):
    unlinked.post(FETCH).respond(
        json={"commits": [], "errors": ["Permission denied (publickey)."] if fetch_failed else []}
    )
    unlinked.get(f"commits/{SHA}/").respond(404, json={"detail": "Commit not found."})
    async with token_server.client() as client:
        result = await client.call_tool("create_project", CREATE)
    assert result.structured_content == {
        **HANDOFF,
        "fetch_status": "failed" if fetch_failed else "complete",
        "next": "check_repository" if fetch_failed else "verify_revision",
        "message": "Check repository settings. Fetch failed: Permission denied (publickey)."
        if fetch_failed
        else f'Verify the default branch and its pushed HEAD. Valohai API request GET commits/{SHA}/ failed with HTTP 404: {{"detail":"Commit not found."}}',
    }


async def test_concurrent_creates_check_again_after_linking(token_server: ASGIServer, unlinked: respx.MockRouter):
    def repositories(request):
        rows = [{"project": CHURN, "url": REMOTE}] if unlinked["link"].called else []
        return httpx.Response(200, json=page(rows))

    unlinked["repos"].mock(side_effect=repositories)
    unlinked.post(FETCH).respond(202, json={"id": PROJECT_ID})
    unlinked.get(f"repository-fetches/{PROJECT_ID}/").respond(json={"status": "running"})
    async with token_server.client() as first, token_server.client() as second:
        results = await asyncio.gather(
            first.call_tool("create_project", CREATE),
            second.call_tool("create_project", CREATE),
            return_exceptions=True,
        )
    assert unlinked["create"].call_count == 1
    assert any(isinstance(r, ToolError) and "PROJECT_REMOTE_EXISTS" in str(r) for r in results)
    assert next(r.structured_content for r in results if not isinstance(r, Exception)) == {
        **HANDOFF,
        "fetch_status": "pending",
        "next": "check_repository",
        "message": "Fetch is pending. Check repository settings before running.",
    }
