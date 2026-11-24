import? 'justfile.local'

_default:
    @just --list

# run the MCP server (configured with VALOHAI_* environment variables)
serve:
    uv run --active valohai-mcp

# run the tests
test *args:
    uv run --active pytest {{args}}

# run the linters and formatters
lint:
    prek run --all-files
