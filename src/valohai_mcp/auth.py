from fastmcp.server.auth import AccessToken, RemoteAuthProvider, TokenVerifier
from fastmcp.server.dependencies import get_access_token, get_http_request
from pydantic import AnyHttpUrl, ConfigDict, TypeAdapter

from valohai_mcp.api import ValohaiAPI, ValohaiAPIError
from valohai_mcp.settings import Settings

#: `api:read` issues a read-only API token, `api` a full one (see Valohai's OIDC provider).
SCOPES = ["api:read", "api"]

#: Keeps `https://app.valohai.com` as is, as the MCP SDK's metadata model does. Plain `AnyHttpUrl` would add a
#: trailing slash, and clients compare the authorization server URL to Valohai's issuer exactly (RFC 8414).
_ISSUER_URL = TypeAdapter(AnyHttpUrl, config=ConfigDict(url_preserve_empty_path=True))


class ValohaiTokenVerifier(TokenVerifier):
    """
    Valohai access tokens are opaque, so a token is checked by asking the API who it belongs to.
    """

    def __init__(self, valohai_url: str) -> None:
        super().__init__()
        self.valohai_url = valohai_url

    async def verify_token(self, token: str) -> AccessToken | None:
        try:
            me = await ValohaiAPI(self.valohai_url, token, client_ip=get_client_ip()).get("users/me/")
        except ValohaiAPIError as e:
            if e.status_code in {401, 403}:
                return None
            raise
        return AccessToken(token=token, client_id=str(me["username"]), scopes=[])


def create_auth_provider(settings: Settings) -> RemoteAuthProvider:
    return RemoteAuthProvider(
        token_verifier=ValohaiTokenVerifier(settings.valohai_url),
        authorization_servers=[_ISSUER_URL.validate_python(settings.valohai_url)],
        base_url=settings.public_url,
        scopes_supported=SCOPES,
    )


def get_request_api(settings: Settings) -> ValohaiAPI:
    """
    The Valohai API, authenticated as the user of the current MCP request:
    the holder of `VALOHAI_TOKEN` in token mode, otherwise the OAuth caller.
    """
    if settings.valohai_token:
        return ValohaiAPI(
            settings.valohai_url,
            settings.valohai_token,
            auth_error_hint="Valohai rejected VALOHAI_TOKEN. Check the token the server was started with.",
            client_ip=get_client_ip(),
        )
    token = get_access_token()
    if token is None:
        raise RuntimeError("A tool was called without an authenticated request; the server must require auth")
    return ValohaiAPI(settings.valohai_url, token.token, client_ip=get_client_ip())


def get_client_ip() -> str | None:
    """
    The address of the MCP client making the current HTTP request. Behind a reverse proxy, uvicorn takes it from
    `X-Forwarded-For` when the proxy is one it trusts (`FORWARDED_ALLOW_IPS`, by default localhost).
    """
    # Starlette has no client address when the ASGI server gives none (e.g. over a Unix socket)
    client = get_http_request().client
    return client.host if client else None
