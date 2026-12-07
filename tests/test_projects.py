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
    ],
)
def test_normalize_git_url(url: str):
    assert normalize_git_url(url) == "github.com/acme/churn"


async def test_find_project_by_remote(server: ASGIServer, valohai_api: respx.MockRouter):
    """SSH and HTTPS remotes of one repository match, and every matching project is listed."""
    valohai_api.get("repositories/").respond(json=page(REPOSITORIES))

    async with server.client(headers={"Authorization": f"Bearer {VALID_TOKEN}"}) as client:
        result = await client.call_tool("find_project", {"git_remote_url": "https://github.com/acme/churn.git"})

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


async def test_project_not_found(server: ASGIServer, valohai_api: respx.MockRouter):
    valohai_api.get("repositories/").respond(json=page(REPOSITORIES, more=True))

    async with server.client(headers={"Authorization": f"Bearer {VALID_TOKEN}"}) as client:
        with pytest.raises(ToolError, match=r"^PROJECT_NOT_FOUND: .* 'git@github.com:acme/new.git' among the"):
            await client.call_tool("find_project", {"git_remote_url": "git@github.com:acme/new.git"})
