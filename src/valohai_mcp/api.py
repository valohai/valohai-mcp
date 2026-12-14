from dataclasses import dataclass
from importlib.metadata import version

import httpx
from fastmcp.exceptions import ToolError

type JSONValue = dict[str, JSONValue] | list[JSONValue] | str | int | float | bool | None
type JSONObject = dict[str, JSONValue]
type QueryParams = dict[str, str | int | list[str]]  # a list repeats the parameter

REQUEST_TIMEOUT_SECONDS = 30
USER_AGENT = f"valohai-mcp/{version('valohai-mcp')}"


class ValohaiAPIError(ToolError):
    def __init__(self, path: str, status_code: int, body: str, hint: str | None = None) -> None:
        message = f"Valohai API request GET {path} failed with HTTP {status_code}: {body}"
        super().__init__(f"{message}\n{hint}" if hint else message)
        self.status_code = status_code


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
        async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT_SECONDS) as client:
            resp = await client.get(
                f"{self.base_url}/api/v0/{path}",
                params=params,
                headers=self._headers(),
            )
        if resp.status_code != 200:
            hint = self.auth_error_hint if error_code(resp) == "authentication_failed" else None
            raise ValohaiAPIError(path, resp.status_code, resp.text, hint)
        return resp.json()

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
