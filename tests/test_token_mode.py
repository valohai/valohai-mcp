import pytest
import respx
from fastmcp.exceptions import ToolError
from fastmcp.utilities.tests import ASGIServer

from tests.conftest import VALID_TOKEN


async def test_tools_use_valohai_token(token_server: ASGIServer, valohai_api: respx.MockRouter):
    """The client sends no credentials; the server calls Valohai with `VALOHAI_TOKEN`."""
    route = valohai_api.get("executions/", headers={"Authorization": f"Token {VALID_TOKEN}"}).respond(
        json={"next": None, "previous": None, "results": []},
    )
    async with token_server.client() as client:
        result = await client.call_tool("list_failed_executions", {"only_mine": False})
    assert route.called
    assert result.structured_content == {"result": []}


async def test_rejected_token_is_named(token_server: ASGIServer, valohai_api: respx.MockRouter):
    valohai_api.get("executions/").respond(403, json={"message": "Invalid token.", "code": "authentication_failed"})
    async with token_server.client() as client:
        with pytest.raises(ToolError) as error:
            await client.call_tool("list_failed_executions", {"only_mine": False})
    assert str(error.value) == (
        'Valohai API request GET executions/ failed with HTTP 403: {"message":"Invalid token.","code":"authentication_failed"}\n'
        "Valohai rejected VALOHAI_TOKEN. Check the token the server was started with."
    )
