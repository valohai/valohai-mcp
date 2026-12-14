from dataclasses import dataclass

import httpx
from fastmcp.exceptions import ToolError

type JSONValue = dict[str, JSONValue] | list[JSONValue] | str | int | float | bool | None
type JSONObject = dict[str, JSONValue]
type QueryParams = dict[str, str | int | list[str]]  # a list repeats the parameter

REQUEST_TIMEOUT_SECONDS = 30


class ValohaiAPIError(ToolError):
    def __init__(self, path: str, resp: httpx.Response, auth_error_hint: str | None) -> None:
        self.status_code = resp.status_code
        self.authentication_failed = error_code(resp) == "authentication_failed"
        message = f"Valohai API request GET {path} failed with HTTP {self.status_code}: {resp.text}"
        if self.authentication_failed and auth_error_hint:
            message += f"\n{auth_error_hint}"
        super().__init__(message)


@dataclass(frozen=True)
class ValohaiAPI:
    """The Valohai REST API (`/api/v0/`), called on behalf of the holder of `token`."""

    base_url: str
    token: str
    #: Added to the error when Valohai rejects the token.
    auth_error_hint: str | None = None

    async def get(self, path: str, params: QueryParams | None = None) -> JSONObject:
        async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT_SECONDS) as client:
            resp = await client.get(
                f"{self.base_url}/api/v0/{path}",
                params=params,
                headers={"Authorization": f"Token {self.token}"},
            )
        if resp.status_code != 200:
            raise ValohaiAPIError(path, resp, self.auth_error_hint)
        return resp.json()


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
