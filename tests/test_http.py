from fastmcp.utilities.tests import ASGIServer


async def test_foreign_origin_is_refused(server: ASGIServer):
    """A web page on another site can't call the server through the user's browser."""
    async with server.http_client(headers={"Origin": "https://evil.example"}) as client:
        resp = await client.post("/mcp", json={})
    assert resp.status_code == 403


async def test_foreign_host_is_refused(server: ASGIServer):
    """DNS rebinding: a name that resolves to localhost doesn't make the request local."""
    async with server.http_client(headers={"Host": "evil.example"}) as client:
        resp = await client.post("/mcp", json={})
    assert resp.status_code == 421
