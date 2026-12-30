# valohai-mcp (research preview)

An [MCP](https://modelcontextprotocol.io) server for Valohai. It lets AI assistants (Claude Code, Claude Desktop, IDE agents) work with Valohai as the signed-in user. For example, you can ask "find my latest failed execution and explain what happened".

This is a research preview: tools, their output and the hosted server may change or break without notice.

## Install in Claude Code

```sh
claude mcp add --transport http valohai https://mcp.valohai.com/mcp
```

Then run `/mcp` in Claude Code, choose `valohai` and sign in to Valohai. Ask "find my latest failed execution and explain what happened", or run `/mcp__valohai__explain_latest_failure`. In a repository with a Valohai project, ask "run my training step on Valohai", or run `/mcp__valohai__run_step`.

Signing in gives the server a Valohai access token. A read-only token (`api:read` scope) can't change data; a full one (`api` scope) can. The tools see only what you can see in Valohai.

## Run it locally

Install [uv](https://docs.astral.sh/uv/) and clone this repository. Create a Valohai API token at `<your Valohai URL>/auth/tokens/`; it can be read-only. Keep the token in a variable or a secret store rather than typing it on the command line, where it would end up in your shell history.

### With a Bearer token from the client

Run the server against your Valohai installation:

```sh
VALOHAI_HOST=https://valohai.example.com uv run valohai-mcp
```

Connect Claude Code, sending your token with each request:

```sh
claude mcp add --transport http valohai http://localhost:8765/mcp --header "Authorization: Bearer $VALOHAI_TOKEN"
```

The server checks the token with Valohai and uses it to call the Valohai API. The client saves the token in its configuration.

### With `VALOHAI_HOST` and `VALOHAI_TOKEN`

Run the server in token mode:

```sh
VALOHAI_HOST=https://valohai.example.com VALOHAI_TOKEN="$VALOHAI_TOKEN" uv run valohai-mcp
```

Connect Claude Code with no credentials:

```sh
claude mcp add --transport http valohai http://localhost:8765/mcp
```

The server uses the token for every Valohai API call. It doesn't check the token when it starts: if Valohai rejects it, tool calls fail with an error that says so. Check the token with `curl -H "Authorization: Token $VALOHAI_TOKEN" https://valohai.example.com/api/v0/users/me/`.

Anything that can reach the server's port acts as the token's user, except web pages in a browser, which the server refuses by their `Host` and `Origin` headers. Keep the server on localhost.

### Configuration

| Variable                                | Default                   | Meaning                                                                  |
| --------------------------------------- | ------------------------- | ------------------------------------------------------------------------ |
| `VALOHAI_HOST`                          | `https://app.valohai.com` | The Valohai installation. It must equal that installation's OIDC issuer. |
| `VALOHAI_TOKEN`                         | none (OAuth mode)         | Token mode: every API call uses this token, and clients don't sign in    |
| `VALOHAI_MCP_HOST`                      | `localhost`               | Address to listen on                                                     |
| `VALOHAI_MCP_PORT`                      | `8765`                    | Port to listen on                                                        |
| `VALOHAI_MCP_PUBLIC_URL`                | `http://{host}:{port}`    | The URL that MCP clients use to reach this server                        |
| `VALOHAI_MCP_SENTRY_DSN`                | none (off)                | Report crashes to this Sentry project; see [Sentry](#sentry)             |
| `VALOHAI_MCP_SENTRY_TRACES_SAMPLE_RATE` | `0` (off)                 | The share of requests to trace in Sentry, from 0 to 1                    |
| `VALOHAI_MCP_SENTRY_TRACE_PROPAGATION`  | `false`                   | `true`: send Sentry's tracing headers to Valohai, to join traces there   |
| `VALOHAI_MCP_SENTRY_USER_INFO`          | `false`                   | `true`: tell Sentry the user's Valohai username and IP address           |

### Sentry

The server can report its crashes to [Sentry](https://sentry.io). Install the `sentry` extra and set the DSN:

```sh
VALOHAI_MCP_SENTRY_DSN=https://…@….ingest.sentry.io/… uv run --extra sentry valohai-mcp
```

`SENTRY_ENVIRONMENT` names the environment (by default `production`).
Errors that a tool returns on purpose, such as "execution not found", aren't reported.
Request headers and bodies, tool arguments and results, and local variables aren't collected.

### Health check

`GET /health` answers `200 OK` while the server is running. It needs no token and doesn't call Valohai, so it's a liveness check: it doesn't tell whether Valohai is reachable.

The server refuses requests whose `Host` isn't localhost or the host of `VALOHAI_MCP_PUBLIC_URL`, with 421. A probe that connects by IP address, such as a Kubernetes `httpGet` probe, must send that host in its `Host` header.

## Tools and prompts

| Name                            | Kind   | What it does                                                                                                                                   |
| ------------------------------- | ------ | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| `get_context`                   | tool   | Orientation: the user's projects, or for one project its newest commit and what it defines, environments, and unfinished and recent work       |
| `find_project`                  | tool   | The projects for a Git remote URL (SSH and HTTPS forms alike) and/or a project name                                                            |
| `suggest_project_settings`      | tool   | Suggest a name, owner and defaults for an unlinked repository, with the reasons for each                                                       |
| `create_project`                | tool   | Preview project creation or, after approval, create the project, link its Git remote and verify the fetch                                      |
| `list_pipelines`                | tool   | Pipeline definitions at a fetched commit or branch, with nodes, target parameter types and defaults                                            |
| `list_steps`                    | tool   | The steps of a project's `valohai.yaml` at a commit or branch, with their parameters, inputs and environment                                   |
| `list_environments`             | tool   | The environments a project can run in, the default first: GPU, description, price per hour, queue length                                       |
| `start_pipeline`                | tool   | Preview or start a named pipeline or a one-off graph of existing steps. Defaults to preview; starting requires the full commit identifier       |
| `start_execution`               | tool   | Start a step at a pushed commit, after checking parameters, inputs and environment; `dry_run` only checks                                      |
| `get_pipeline_status`           | tool   | Overall status, node states and latest metrics. Pass the cursor to see only changed nodes                                                       |
| `get_pipeline_report`           | tool   | A finished pipeline's graph, execution results, metadata, outputs and log tails                                                                |
| `get_execution_status`          | tool   | How an execution is doing: status, latest metrics, CPU, memory and GPU use, and log lines since a cursor                                       |
| `get_execution_logs`            | tool   | An execution's log: the last lines, or the lines since a cursor                                                                                |
| `get_execution_report`          | tool   | A finished execution's summary: what ran, outcome, timing, price, metrics, resource use and outputs                                            |
| `stop_execution`                | tool   | Stop a queued or running execution                                                                                                             |
| `list_executions`               | tool   | The most recent executions, by default only the user's own; can be filtered by status, step and tags                                           |
| `get_execution_failure_details` | tool   | For one execution, given by ID, URL or counter (by default the user's latest failure): what ran, the status log, alerts and the end of the log |
| `compare_executions`            | tool   | Two executions side by side (by default the user's latest and the previous one of its step): what each is, what it ran, its price and metrics  |
| `explain_latest_failure`        | prompt | "Find my latest failed execution and explain what happened"                                                                                    |
| `run_step`                      | prompt | "Run a step of this repository on Valohai, follow it, and report on it when it finishes"                                                       |

## Run a step and follow it

The server can't see your machine, so the agent reads the Git remote and branch locally and passes them in, and only pushed commits can run: Valohai fetches them from your Git host. Starting an execution needs a token that can make changes (scope `api`) and costs money, so the agent confirms what it will run first.

If the pushed remote has no project, the agent proposes settings from your recent projects and asks before creating one. It returns the project ID, fetch outcome, and an optional `vh project link` command for your local folder. If setup is incomplete, fix the returned project rather than creating another. Approval to create a project does not start an execution.

> **You:** Run my training step with learning_rate=0.01
>
> **Agent:** _(runs `git remote get-url origin` and `git branch --show-current`, then calls `find_project`, `list_steps` and `start_execution` with `dry_run`)_ I'll run `train` in acme/churn at commit `4c305af` (main) on `aws-gpu` (1x T4, $0.53/h), with epochs=10, learning_rate=0.01 and dataset `s3://acme/data.csv`. Start it?
>
> **You:** Yes
>
> **Agent:** _(calls `start_execution`)_ Started #42: https://app.valohai.com/p/acme/churn/execution/…/
>
> **You:** How is it doing?
>
> **Agent:** _(calls `get_execution_status` with the cursor from its last call)_ It's at epoch 6 of 10 after 4 min; loss is down from 2.31 to 0.84. The GPU is at 92 %.
>
> **You:** Tell me when it's done.
>
> **Agent:** _(calls `get_execution_status` every minute until it has finished, then `get_execution_report`)_ #42 completed in 7 min 12 s (38 s queued), for $0.06. Final loss 0.61 (best 0.59 at epoch 9), accuracy 0.83. It saved `model.pt` (44 MB, `datum://…`).

No tool waits for a run: each call returns at once, and the agent follows a run by calling `get_execution_status` again with the `next_cursor` it got, which returns only the log lines since. The alternatives in MCP don't fit yet:

- Progress notifications belong to one tool call, so they would need a call that lasts as long as the run, minutes to hours, past what clients and proxies keep a request open for.
- Resource subscriptions (`resources/subscribe`) would let the server tell the client that an execution changed, but the server would have to poll Valohai for every subscribed execution and hold a stream open to each client, and clients don't yet turn an update into a turn of the conversation by themselves.
- Tasks, which newer MCP versions add for long-running work, are the closest fit: a tool call that runs in the background and that the client polls. Starting and following a run could move to them once the target clients and FastMCP support them well; the polling tools stay useful for runs started elsewhere.

## How it works

Valohai is the OAuth authorization server. When an MCP client connects, it finds Valohai through this server's metadata, registers itself, and asks the user to sign in to Valohai and approve access. The Valohai access token it receives is sent with each MCP request, and this server uses it to call the Valohai API. In OAuth mode, this server stores no credentials; in token mode, it holds the token from its environment.

```
MCP client ──(MCP, Bearer token)──> valohai-mcp ──(Bearer token)──> Valohai API (/api/v0/)
     └──(discovery, registration, sign-in, token)──> Valohai OAuth (/oidc/…)
```

## Development

Install [uv](https://docs.astral.sh/uv/), [just](https://just.systems/) and [prek](https://prek.j178.dev/).

```sh
just setup        # Python, dependencies and commit hooks
just serve        # run the server (configured with VALOHAI_* environment variables)
just dev-client   # check the OAuth flow by hand against a running server
just test         # pytest
just test-all     # pytest on all supported Python versions
just lint         # prek: ruff, typos, whitespace
```

Put your own recipes in `justfile.local`; it is imported when it exists and ignored by git.

See [AGENTS.md](AGENTS.md) for the code layout and conventions.
