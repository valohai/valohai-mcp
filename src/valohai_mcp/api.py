from dataclasses import dataclass
from importlib.metadata import version

import httpx
from fastmcp.exceptions import ToolError

type JSONValue = dict[str, JSONValue] | list[JSONValue] | str | int | float | bool | None
type JSONObject = dict[str, JSONValue]
type QueryParams = dict[str, str | int | list[str]]  # a list repeats the parameter

REQUEST_TIMEOUT_SECONDS = 30
USER_AGENT = f"valohai-mcp/{version('valohai-mcp')}"

READ_ONLY_HINT = (
    "The Valohai token is read-only. To make changes, sign in to Valohai again and approve full access (scope "
    "`api`), or in token mode start the server with a VALOHAI_TOKEN that isn't read-only."
)


class ValohaiAPIError(ToolError):
    def __init__(self, method: str, path: str, resp: httpx.Response, auth_error_hint: str | None) -> None:
        self.status_code = resp.status_code
        code = error_code(resp)
        self.authentication_failed = code == "authentication_failed"
        hint = {"authentication_failed": auth_error_hint, "token_read_only": READ_ONLY_HINT}.get(code)
        message = f"Valohai API request {method} {path} failed with HTTP {self.status_code}: {resp.text}"
        super().__init__(f"{message}\n{hint}" if hint else message)


@dataclass(frozen=True)
class ValohaiAPI:
    """The Valohai REST API (`/api/v0/`), called on behalf of the holder of `token`."""

    base_url: str
    token: str
    #: Added to the error when Valohai rejects the token.
    auth_error_hint: str | None = None
    #: The MCP client's address, sent as `X-Forwarded-For` so Valohai can see who is calling through this server.
    client_ip: str | None = None

    async def get(self, path: str, params: QueryParams | None = None) -> JSONObject:
        return await self.request("GET", path, params=params)

    async def post(self, path: str, body: JSONObject, params: QueryParams | None = None) -> JSONObject:
        """POST `body` as JSON. This changes data, so a read-only token is refused."""
        return await self.request("POST", path, params=params, body=body)

    async def request(
        self,
        method: str,
        path: str,
        *,
        params: QueryParams | None = None,
        body: JSONObject | None = None,
        also_accept: tuple[int, ...] = (),
    ) -> JSONObject:
        async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT_SECONDS) as client:
            resp = await client.request(
                method,
                f"{self.base_url}/api/v0/{path}",
                params=params,
                json=body,
                headers=self._headers(),
            )
        if not resp.is_success and resp.status_code not in also_accept:
            raise ValohaiAPIError(method, path, resp, self.auth_error_hint)
        # 204 No Content, such as an execution's stats before it has any
        return resp.json() if resp.content else {}

    def _headers(self) -> dict[str, str]:
        headers = {"Authorization": f"Token {self.token}", "User-Agent": USER_AGENT}
        if self.client_ip:
            headers["X-Forwarded-For"] = self.client_ip
        return headers


def error_code(resp: httpx.Response) -> str | None:
    """
    The `code` of a Valohai API error, which tells a rejected token (`authentication_failed`) from a
    permission refusal; both can be HTTP 403.
    """
    try:
        body = resp.json()
    except ValueError:
        # an error page from a proxy or a crashed server isn't JSON
        return None
    return body.get("code") if isinstance(body, dict) else None
