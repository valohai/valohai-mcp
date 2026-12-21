import httpx
import pytest
import respx
from fastmcp.utilities.tests import ASGIServer
from mcp.shared.exceptions import MCPError

from tests.conftest import VALID_TOKEN, VALOHAI_HOST
from valohai_mcp.api import USER_AGENT


async def test_unauthenticated_client_is_pointed_to_valohai(server: ASGIServer):
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app), base_url="http://127.0.0.1") as client:
        resp = await client.post("/mcp", json={})
        assert resp.status_code == 401
        assert (
            'resource_metadata="http://127.0.0.1/.well-known/oauth-protected-resource/mcp"'
            in resp.headers["WWW-Authenticate"]
        )
        metadata = (await client.get("/.well-known/oauth-protected-resource/mcp")).json()
    assert metadata["resource"] == "http://127.0.0.1/mcp"
    assert metadata["authorization_servers"] == [VALOHAI_HOST]
    assert metadata["scopes_supported"] == ["api:read", "api"]


async def test_invalid_token_is_rejected(server: ASGIServer):
    with pytest.raises(MCPError):
        async with server.client(headers={"Authorization": "Bearer vhoat_invalid"}):
            pass


async def test_valohai_sees_client_ip(server: ASGIServer, valohai_api: respx.MockRouter):
    """The token check and the tool's own calls both tell Valohai who is calling, and through what."""
    valohai_api.get("executions/").respond(json={"next": None, "previous": None, "results": []})
    async with server.client(headers={"Authorization": f"Bearer {VALID_TOKEN}"}) as client:
        await client.call_tool("list_executions", {"only_mine": False})
    calls = {(call.request.url.path, call.request.headers["X-Forwarded-For"]) for call in valohai_api.calls}
    assert calls == {("/api/v0/users/me/", "127.0.0.1"), ("/api/v0/executions/", "127.0.0.1")}
    assert {call.request.headers["User-Agent"] for call in valohai_api.calls} == {USER_AGENT}
