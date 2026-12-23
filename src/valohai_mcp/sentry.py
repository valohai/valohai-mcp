"""Optional error reporting to Sentry (the `sentry` extra)."""

import logging
from importlib.metadata import version
from typing import TYPE_CHECKING

from valohai_mcp.settings import Settings

if TYPE_CHECKING:
    from sentry_sdk.types import Event, Hint


def init_sentry(settings: Settings) -> None:
    """Start reporting to Sentry if a DSN is set. Call this before `create_server`: the SDK patches the MCP server."""
    if not settings.sentry_dsn:
        return
    try:
        import sentry_sdk  # ruff: ignore[import-outside-top-level]  # an optional dependency
        from sentry_sdk.integrations.logging import LoggingIntegration, ignore_logger_for_events  # ruff: ignore[import-outside-top-level]
        from sentry_sdk.integrations.mcp import MCPIntegration  # ruff: ignore[import-outside-top-level]
    except ImportError as e:
        raise RuntimeError(
            "VALOHAI_MCP_SENTRY_DSN is set, but the Sentry SDK isn't installed. Install valohai-mcp[sentry].",
        ) from e

    # access log lines have the client's IP address, and would be sent as breadcrumbs
    ignore_logger_for_events("uvicorn.access")
    sentry_sdk.init(
        dsn=settings.sentry_dsn,
        release=f"valohai-mcp@{version('valohai-mcp')}",
        traces_sample_rate=settings.sentry_traces_sample_rate or None,
        ignore_spans=[{"attributes": {"url.path": "/health"}}],
        integrations=[
            MCPIntegration(),
            LoggingIntegration(level=None, event_level=logging.ERROR),
        ],
        before_send=_only_exceptions,
        data_collection={
            "user_info": settings.sentry_user_info,
            "cookies": {"mode": "off"},
            "http_headers": {"request": {"mode": "off"}},
            "http_bodies": [],
            "url_query_params": {"mode": "off"},
            "mcp": {"inputs": False, "outputs": False},
            "stack_frame_variables": False,
        },
        # the SDK's default is to add tracing headers to every outgoing request
        trace_propagation_targets=[settings.valohai_url] if settings.sentry_trace_propagation else [],
    )


def _only_exceptions(event: Event, hint: Hint) -> Event | None:
    """Drop errors logged without a traceback: a `ToolError` is an answer to the model, not a crash."""
    return event if hint.get("exc_info") else None
