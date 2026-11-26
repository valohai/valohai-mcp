import httpx
import pytest
from fastmcp.utilities.tests import ASGIServer
from mcp.shared.exceptions import MCPError

from tests.conftest import VALOHAI_HOST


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
    assert metadata["scopes_supported"] == ["token:read", "token"]


async def test_invalid_token_is_rejected(server: ASGIServer):
    with pytest.raises(MCPError):
        async with server.client(headers={"Authorization": "Bearer vhoat_invalid"}):
            pass
