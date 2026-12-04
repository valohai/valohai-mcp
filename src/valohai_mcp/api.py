from dataclasses import dataclass
from itertools import islice

import httpx
from fastmcp.exceptions import ToolError

type JSONValue = dict[str, JSONValue] | list[JSONValue] | str | int | float | bool | None
type JSONObject = dict[str, JSONValue]
type QueryParams = dict[str, str | int | list[str]]  # a list repeats the parameter

REQUEST_TIMEOUT_SECONDS = 30
MAX_ERROR_CODES = 3
# Only forward recognized diagnostics for project setup. Arbitrary error attributes can echo secrets.
_SETUP_CODES = {
    "authentication_failed",
    "token_read_only",
    "token_expired",
    "permission_denied",
    "unique",
    "invalid",
    "required",
    "blank",
    "max_length",
    "not_found",
    "invalid_url_scheme",
    "policy_error",
    "private_key_required",
    "private_keys_disabled",
    "private_key_not_supported",
}


class ValohaiAPIError(ToolError):
    def __init__(self, path: str, method: str, response: httpx.Response, auth_hint: str | None) -> None:
        self.method = method
        self.status_code = response.status_code
        self.codes = error_codes(response)
        self.summary = f"HTTP {self.status_code}" + (f" ({', '.join(self.codes)})" if self.codes else "")
        if method != "GET":
            body = "The write was not confirmed."
        elif response.is_server_error:
            body = "Check the Valohai API before retrying this read."
        else:
            body = response.text
        message = f"Valohai API request {method} {path} failed with HTTP {self.status_code}: {body}"
        if auth_hint and "authentication_failed" in self.codes:
            message += f"\n{auth_hint}"
        super().__init__(message)


@dataclass(frozen=True)
class ValohaiAPI:
    """The Valohai REST API (`/api/v0/`), called on behalf of the holder of `token`."""

    base_url: str
    token: str
    #: Added to the error when Valohai rejects the token.
    auth_error_hint: str | None = None

    async def get(self, path: str, params: QueryParams | None = None) -> JSONObject:
        return (await self._request("GET", path, params=params)).json()

    async def post(self, path: str, json: JSONObject, *, expected: tuple[int, ...] = (201,)) -> httpx.Response:
        return await self._request("POST", path, json=json, expected=expected)

    async def patch(self, path: str, json: JSONObject) -> httpx.Response:
        return await self._request("PATCH", path, json=json)

    async def _request(
        self,
        method: str,
        path: str,
        *,
        params: QueryParams | None = None,
        json: JSONObject | None = None,
        expected: tuple[int, ...] = (200,),
    ) -> httpx.Response:
        async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT_SECONDS) as client:
            resp = await client.request(
                method,
                f"{self.base_url}/api/v0/{path}",
                params=params,
                json=json,
                headers={"Authorization": f"Token {self.token}"},
            )
        if resp.status_code not in expected:
            raise ValohaiAPIError(path, method, resp, self.auth_error_hint)
        return resp


def error_codes(resp: httpx.Response) -> tuple[str, ...]:
    """Read only known codes from a REST error or its field-validation errors, never free-form messages."""
    try:
        body = resp.json()
    except ValueError:
        return ()  # A proxy or a crashed server may return HTML.
    # Valohai returns a single error, a list of errors, or a mapping of field names to errors.
    nodes = body if isinstance(body, list) else [body]
    if isinstance(body, dict):
        for value in islice(body.values(), 20):
            nodes.extend(value[:10] if isinstance(value, list) else [value])
    codes = []
    for node in islice(nodes, 40):
        code = node.get("code") if isinstance(node, dict) else None
        if isinstance(code, str) and code in _SETUP_CODES and code not in codes:
            codes.append(code)
            if len(codes) == MAX_ERROR_CODES:
                break
    return tuple(codes)
