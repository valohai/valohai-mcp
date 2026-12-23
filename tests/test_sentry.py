import logging
from collections.abc import Iterator
from dataclasses import replace

import httpx
import pytest
import respx
import sentry_sdk
from fastmcp.exceptions import ToolError
from fastmcp.utilities.tests import ASGIServer
from sentry_sdk.envelope import Envelope
from sentry_sdk.transport import Transport

from tests.conftest import VALID_TOKEN, VALOHAI_HOST
from valohai_mcp.sentry import init_sentry
from valohai_mcp.settings import Settings

SETTINGS = Settings.from_env(
    {
        "VALOHAI_HOST": VALOHAI_HOST,
        "VALOHAI_MCP_SENTRY_DSN": "https://key@sentry.test/1",
        "VALOHAI_MCP_SENTRY_TRACES_SAMPLE_RATE": "1",
    },
)


class RecordingTransport(Transport):
    def __init__(self) -> None:
        super().__init__()
        self.envelopes: list[Envelope] = []

    def capture_envelope(self, envelope: Envelope) -> None:
        self.envelopes.append(envelope)

    @property
    def events(self) -> list[dict]:
        return [event for envelope in self.envelopes if (event := envelope.get_event())]


@pytest.fixture
def sentry(request: pytest.FixtureRequest) -> Iterator[RecordingTransport]:
    """Sentry, set up with `SETTINGS` or the settings given as an indirect parameter."""
    init_sentry(getattr(request, "param", SETTINGS))
    client = sentry_sdk.get_client()
    client.transport = transport = RecordingTransport()
    yield transport
    client.close()
    sentry_sdk.get_global_scope().set_client(None)


async def test_only_crashes_are_reported(
    sentry: RecordingTransport,
    server: ASGIServer,
    valohai_api: respx.MockRouter,
):
    def crash(request: httpx.Request) -> httpx.Response:
        # uvicorn's access log, which the test server doesn't have, has the client's IP address
        logging.getLogger("uvicorn.access").warning("203.0.113.77:0 - POST /mcp")
        return httpx.Response(200, json={"unexpected": "secret-data"})

    executions = valohai_api.get("executions/")
    async with server.client(auth=VALID_TOKEN) as client, server.http_client() as http_client:
        await http_client.get("/health")
        executions.respond(404, json={"message": "Not found."})
        with pytest.raises(ToolError):
            await client.call_tool("list_executions", {"step": "secret-step"})
        executions.mock(side_effect=crash)
        with pytest.raises(ToolError):
            await client.call_tool("list_executions", {"step": "secret-step"})
    sentry_sdk.flush()

    assert [event["exception"]["values"][-1]["type"] for event in sentry.events] == ["KeyError"]
    sent = b"".join(envelope.serialize() for envelope in sentry.envelopes).decode()
    assert "tools/call list_executions" in sent  # traced
    for unwanted in (VALID_TOKEN, "alice", "secret-step", "secret-data", "/health", "203.0.113.77"):
        assert unwanted not in sent
    assert "sentry-trace" not in executions.calls.last.request.headers


@pytest.mark.parametrize(
    "sentry",
    [replace(SETTINGS, sentry_trace_propagation=True, sentry_user_info=True)],
    indirect=True,
)
async def test_opt_ins(sentry: RecordingTransport, server: ASGIServer, valohai_api: respx.MockRouter):
    executions = valohai_api.get("executions/").respond(json={"unexpected": "data"})
    async with server.client(auth=VALID_TOKEN) as client:
        with pytest.raises(ToolError):
            await client.call_tool("list_executions", {})
    sentry_sdk.flush()

    [event] = sentry.events
    assert event["user"] == {"username": "alice"}
    assert "sentry-trace" in executions.calls.last.request.headers
