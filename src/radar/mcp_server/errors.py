"""Error-message constants shared by the MCP server and the MCP client wrapper."""

from __future__ import annotations

UNKNOWN_PAPER_PREFIX = "Unknown paper id"
"""Every "paper not found" tool/resource error message starts with this prefix.

`radar.mcp_client.McpRadarTools.get_paper` relies on it to map the error to `None`.
"""
