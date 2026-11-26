from collections.abc import AsyncIterator, Iterator

import pytest
import respx
from fastmcp.utilities.tests import ASGIServer, asgi_server

from valohai_mcp.server import create_server, http_options
from valohai_mcp.settings import Settings

VALOHAI_HOST = "https://valohai.test"
VALID_TOKEN = "vhoat_valid"  # ruff: ignore[hardcoded-password-string]


@pytest.fixture
def valohai_api() -> Iterator[respx.MockRouter]:
    """The Valohai API, knowing one user whose token is `VALID_TOKEN`."""
    with respx.mock(base_url=f"{VALOHAI_HOST}/api/v0/", assert_all_called=False) as router:
        router.get("users/me/", headers={"Authorization": f"Token {VALID_TOKEN}"}).respond(
            json={"id": 1, "username": "alice"},
        )
        router.get("users/me/").respond(401, json={"message": "Invalid token."})
        yield router


@pytest.fixture
async def server(valohai_api: respx.MockRouter) -> AsyncIterator[ASGIServer]:
    settings = Settings(valohai_url=VALOHAI_HOST, public_url="http://127.0.0.1", host="127.0.0.1", port=0)
    async with asgi_server(create_server(settings), **http_options(settings)) as running_server:
        yield running_server


@pytest.fixture
async def token_server(valohai_api: respx.MockRouter) -> AsyncIterator[ASGIServer]:
    """The server in token mode, with `VALID_TOKEN` as `VALOHAI_TOKEN`."""
    settings = Settings(
        valohai_url=VALOHAI_HOST,
        valohai_token=VALID_TOKEN,
        public_url="http://127.0.0.1",
        host="127.0.0.1",
        port=0,
    )
    async with asgi_server(create_server(settings), **http_options(settings)) as running_server:
        yield running_server
