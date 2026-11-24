import? 'justfile.local'

_default:
    @just --list

# run the MCP server (configured with VALOHAI_* environment variables)
serve:
    uv run --active valohai-mcp

# run the OAuth dev client against a running server; scope is token:read or token
dev-client scope="token:read":
    uv run --active dev/oauth_client.py {{scope}}

# run the tests
test *args:
    uv run --active pytest {{args}}

# run the linters and formatters
lint:
    prek run --all-files
