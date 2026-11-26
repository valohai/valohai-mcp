import os
from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class Settings:
    #: The Valohai installation; its API is used for data and as the OAuth authorization server.
    valohai_url: str
    #: Where MCP clients reach this server. Advertised in the protected resource metadata.
    public_url: str
    host: str
    port: int
    #: If set, every API call uses this token and clients don't authenticate (token mode).
    valohai_token: str | None = None

    @classmethod
    def from_env(cls, environ: Mapping[str, str] = os.environ) -> Settings:
        host = environ.get("VALOHAI_MCP_HOST", "localhost")
        port = int(environ.get("VALOHAI_MCP_PORT", "8765"))
        return cls(
            valohai_url=environ.get("VALOHAI_HOST", "https://app.valohai.com").rstrip("/"),
            public_url=environ.get("VALOHAI_MCP_PUBLIC_URL", f"http://{host}:{port}").rstrip("/"),
            host=host,
            port=port,
            # an empty value means unset (OAuth mode)
            valohai_token=environ.get("VALOHAI_TOKEN") or None,
        )
