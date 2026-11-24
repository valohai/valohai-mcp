from dataclasses import dataclass

import httpx
from fastmcp.exceptions import ToolError

type JSONValue = dict[str, JSONValue] | list[JSONValue] | str | int | float | bool | None
type JSONObject = dict[str, JSONValue]
type QueryParams = dict[str, str | int]

REQUEST_TIMEOUT_SECONDS = 30


class ValohaiAPIError(ToolError):
    def __init__(self, path: str, status_code: int, body: str) -> None:
        super().__init__(f"Valohai API request GET {path} failed with HTTP {status_code}: {body}")
        self.status_code = status_code


@dataclass(frozen=True)
class ValohaiAPI:
    """The Valohai REST API (`/api/v0/`), called on behalf of the holder of `token`."""

    base_url: str
    token: str

    async def get(self, path: str, params: QueryParams | None = None) -> JSONObject:
        async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT_SECONDS) as client:
            resp = await client.get(
                f"{self.base_url}/api/v0/{path}",
                params=params,
                headers={"Authorization": f"Bearer {self.token}"},
            )
        if resp.status_code != 200:
            raise ValohaiAPIError(path, resp.status_code, resp.text)
        return resp.json()
