import? 'justfile.local'

_default:
    @just --list

# set up the dev environment: Python, dependencies and commit hooks
setup:
    uv sync --active
    prek install

# run the MCP server (configured with VALOHAI_* environment variables), restarting it when src/ changes
serve:
    uv run --active watchfiles --filter python valohai-mcp src

# run the OAuth dev client against a running server; scope is api:read or api
dev-client scope="api:read":
    uv run --active dev/oauth_client.py {{scope}}

# run the tests
test *args:
    uv run --active pytest {{args}}

# start, follow and report a real execution (needs VALOHAI_TEST_* variables: see tests/test_integration.py)
test-integration *args:
    uv run --active pytest tests/test_integration.py {{args}}

# run the tests on each supported Python version
test-all *args:
    uv run --isolated --python 3.14 pytest {{args}}
    uv run --isolated --python 3.15 pytest {{args}}

# run the linters and formatters
lint:
    prek run --all-files
