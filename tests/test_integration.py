"""
The run-a-step flow against a real Valohai: resolve the project, start a step, follow it to the end, and report.

It starts a real execution, so it runs only when VALOHAI_TEST_HOST, VALOHAI_TEST_TOKEN (a token that can make
changes), VALOHAI_TEST_PROJECT (owner/name) and VALOHAI_TEST_STEP are set. VALOHAI_TEST_PARAMETERS (a JSON object)
and VALOHAI_TEST_ENVIRONMENT (a slug) are optional. Pick a step that finishes in a few minutes.
"""

import asyncio
import contextlib
import json
import os
import time
from collections.abc import AsyncIterator

import pytest
from fastmcp.client import Client
from fastmcp.utilities.tests import asgi_server

from valohai_mcp.server import create_server, http_options
from valohai_mcp.settings import Settings

#: Every tool call must return within this, however long the run takes.
MAX_CALL_SECONDS = 30
MAX_RUN_SECONDS = 600
POLL_SECONDS = 5

pytestmark = pytest.mark.skipif(
    not all(os.environ.get(f"VALOHAI_TEST_{name}") for name in ("HOST", "TOKEN", "PROJECT", "STEP")),
    reason="set VALOHAI_TEST_HOST, VALOHAI_TEST_TOKEN, VALOHAI_TEST_PROJECT and VALOHAI_TEST_STEP to run",
)


@pytest.fixture
async def client() -> AsyncIterator[Client]:
    settings = Settings(
        valohai_url=os.environ["VALOHAI_TEST_HOST"].rstrip("/"),
        valohai_token=os.environ["VALOHAI_TEST_TOKEN"],
        public_url="http://127.0.0.1",
        host="127.0.0.1",
        port=0,
    )
    async with asgi_server(create_server(settings), **http_options(settings)) as server, server.client() as client:
        yield client


async def call(client: Client, tool: str, arguments: dict) -> dict:
    started = time.monotonic()
    result = await client.call_tool(tool, arguments)
    assert time.monotonic() - started < MAX_CALL_SECONDS, f"{tool} took too long"
    return result.structured_content


async def test_run_a_step(client: Client):
    project, step = os.environ["VALOHAI_TEST_PROJECT"], os.environ["VALOHAI_TEST_STEP"]
    arguments = {
        "project": project,
        "step": step,
        "parameters": json.loads(os.environ.get("VALOHAI_TEST_PARAMETERS") or "{}"),
        "environment": os.environ.get("VALOHAI_TEST_ENVIRONMENT") or None,
        "title": "valohai-mcp integration test",
    }

    found = await call(client, "find_project", {"name": project})
    assert [m["name"] for m in found["matches"]] == [project]
    steps = await call(client, "list_steps", {"project": project, "step": step})
    assert [s["name"] for s in steps["steps"]] == [step]
    dry_run = await call(client, "start_execution", {**arguments, "dry_run": True})
    assert dry_run["execution"] is None

    start_time = time.monotonic()
    started = (await client.call_tool("start_execution", arguments)).structured_content["execution"]
    execution = {"execution": started["id"]}
    try:
        lines = await follow(client, execution, start_time)
    except BaseException:
        # a run left behind keeps costing; stopping one that already ended fails, and the first error is what counts
        with contextlib.suppress(Exception):
            await client.call_tool("stop_execution", execution)
        raise

    assert len(lines) == len(set(lines)), "a log line came twice"
    report = await call(client, "get_execution_report", execution)
    assert report["execution"]["id"] == started["id"]
    assert report["outcome"]["status"] == "complete", report["outcome"]


async def follow(client: Client, execution: dict, start_time: float) -> list[str]:
    """The execution's log lines, polled until it finishes."""
    assert time.monotonic() - start_time < MAX_CALL_SECONDS, "start_execution took too long"
    deadline = time.monotonic() + MAX_RUN_SECONDS
    cursor, lines = None, []
    while True:
        status = await call(client, "get_execution_status", {**execution, "since_cursor": cursor})
        cursor = status["log"]["next_cursor"]
        lines += status["log"]["lines"]
        if status["log"]["more"]:
            continue
        if status["finished"]:
            return lines
        assert time.monotonic() < deadline, f"{execution['execution']} didn't finish in {MAX_RUN_SECONDS} s"
        await asyncio.sleep(POLL_SECONDS)
