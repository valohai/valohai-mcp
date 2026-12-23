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
    #: If set, crashes are reported to this Sentry project (needs the `sentry` extra).
    sentry_dsn: str | None = None
    #: The share of requests to trace in Sentry, from 0 (none) to 1 (all).
    sentry_traces_sample_rate: float = 0.0
    #: Send Sentry's tracing headers to Valohai, to continue traces there if both report to the same Sentry organization.
    sentry_trace_propagation: bool = False
    #: Tell Sentry the Valohai username and IP address of who made a request.
    sentry_user_info: bool = False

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
            sentry_dsn=environ.get("VALOHAI_MCP_SENTRY_DSN") or None,
            sentry_traces_sample_rate=float(environ.get("VALOHAI_MCP_SENTRY_TRACES_SAMPLE_RATE") or 0),
            sentry_trace_propagation=_flag(environ, "VALOHAI_MCP_SENTRY_TRACE_PROPAGATION"),
            sentry_user_info=_flag(environ, "VALOHAI_MCP_SENTRY_USER_INFO"),
        )


def _flag(environ: Mapping[str, str], name: str) -> bool:
    return environ.get(name, "").lower() in {"1", "true"}
