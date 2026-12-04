import pytest
import respx
from fastmcp.exceptions import ToolError
from fastmcp.utilities.tests import ASGIServer

from tests.conftest import VALID_TOKEN

AUTH = {"Authorization": f"Bearer {VALID_TOKEN}"}
REMOTE = "https://github.com/Acme/Trainer"
PROJECT_A = "01a1c465-6093-fcd7-4b90-e6a6718273e0"
PROJECT_B = "01a1c489-5007-5aec-d38e-8f0d2d843605"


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
