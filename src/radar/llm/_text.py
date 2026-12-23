"""Helpers for turning LangChain message content into plain text."""

from __future__ import annotations

from typing import Any


def content_text(content: str | list[Any]) -> str:
    """Return the text of a message ``content`` (plain string or list of content blocks)."""
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(str(block.get("text", "")))
    return "".join(parts)
