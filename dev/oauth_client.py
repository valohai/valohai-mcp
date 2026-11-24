"""
Exercise a running server the way an MCP client does: discovery, dynamic client registration and
a browser login on Valohai (PKCE), then call the tools.

    uv run dev/oauth_client.py               # scope token:read (read-only API token)
    uv run dev/oauth_client.py token         # scope token (full API token)
"""

import asyncio
import os
import sys

from fastmcp import Client
from fastmcp.client.auth import OAuth
from key_value.aio.stores.memory import MemoryStore

MCP_URL = os.environ.get("VALOHAI_MCP_URL", "http://localhost:8765/mcp")


async def main(scope: str) -> None:
    # In-memory token storage: every run registers a new client and logs in again.
    auth = OAuth(scopes=[scope], client_name="valohai-mcp dev client", token_storage=MemoryStore())
    async with Client(MCP_URL, auth=auth) as client:
        print("tools:", [t.name for t in await client.list_tools()])
        print("prompts:", [p.name for p in await client.list_prompts()])
        print("\n--- list_failed_executions ---")
        print((await client.call_tool("list_failed_executions", {"limit": 3})).structured_content)
        print("\n--- get_execution_failure_details ---")
        print((await client.call_tool("get_execution_failure_details", {})).structured_content)


asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "token:read"))
