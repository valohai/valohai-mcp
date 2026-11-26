# valohai-mcp for agents

An MCP server for Valohai, built on FastMCP. It is a client of the public Valohai REST API and nothing more.

## Layout

| Path                              | Owns                                                                                   |
| --------------------------------- | -------------------------------------------------------------------------------------- |
| `src/valohai_mcp/server.py`       | `create_server(settings)`: builds the FastMCP app and registers every tool and prompt   |
| `src/valohai_mcp/settings.py`     | `Settings`, read from `VALOHAI_*` environment variables                                |
| `src/valohai_mcp/auth.py`         | Token verification against Valohai, OAuth protected resource metadata, `get_request_api` |
| `src/valohai_mcp/api.py`          | `ValohaiAPI`: thin `httpx` client for `/api/v0/`; API errors become `ToolError`s       |
| `src/valohai_mcp/tools/<area>.py` | Tools for one area of Valohai (`executions`, …), each with a `register(mcp, …)` function |
| `src/valohai_mcp/prompts.py`      | MCP prompts (ready-made tasks for users)                                               |
| `dev/oauth_client.py`             | Manual check of the full OAuth flow against a running server                           |
| `tests/`                          | pytest, through the MCP HTTP transport                                                 |

## How a request flows

In OAuth mode (the default):

1. The MCP client sends a Valohai access token as `Authorization: Bearer …`.
2. `ValohaiTokenVerifier` checks it with `GET /api/v0/users/me/`. Valohai tokens are opaque.
3. A tool calls `get_request_api(settings)` and gets a `ValohaiAPI` that uses the same token. The tool never sees more than the user can see, and a read-only token stays read-only.

In token mode (`VALOHAI_TOKEN` is set), the server has no auth provider and the client sends no credentials. `get_request_api(settings)` returns a `ValohaiAPI` that uses `VALOHAI_TOKEN`, so every request acts as that token's user. Tools don't know which mode is on: `get_request_api` is the only place that decides.

## Conventions

- Use only the public API (`/api/v0/`), as an API client would. Never depend on Valohai internals or its database. If a use case needs data the API doesn't give, the fix belongs in the Valohai API: open an issue for it.
- One area per tools module. Tools fetch, then reduce: return only what a model needs to answer, in a `TypedDict` (this is also the output schema clients see). Bound everything that can grow, such as log lines, list lengths and line lengths, with module constants.
- Fetch independent resources in parallel (`asyncio.gather`).
- Tool docstrings are the documentation the model reads. Say what the tool returns and when to use it instead of another tool.
- Read tools first. A tool that changes data must say so in its docstring, and it can only work with a `token`-scope token. Plan any write tool in an issue before building it.
- API responses are external input: access the fields tools rely on directly (`d["key"]`). For a field the API can return as null, handle `None` explicitly and say why in a comment.
- Errors reach the model as `ToolError` messages. Say what failed and how to fix it.

## Testing

- `uv run pytest`. Warnings are errors.
- Tests call tools through `fastmcp.utilities.tests.asgi_server`, so authentication and the MCP HTTP transport run as in production. The Valohai API is mocked with `respx` (fixture `valohai_api` in `tests/conftest.py`, which already knows one user and token).
- Base the mocked API responses on real ones, trimmed to the fields that matter. Assert the whole tool result.
- Write the fewest tests that prove the change.

## Tooling

- `uv` for environments, `just` for recipes, `prek run --all-files` for lint (ruff, typos, whitespace). Python 3.14, 120 columns.
- Commits: one logical change each, imperative subject.
