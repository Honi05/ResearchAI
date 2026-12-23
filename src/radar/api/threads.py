"""Per-browser conversation thread ids, carried in a cookie."""

from __future__ import annotations

import re
import uuid

from fastapi import Request

THREAD_COOKIE = "radar_thread"
THREAD_COOKIE_MAX_AGE = 60 * 60 * 24 * 30  # 30 days
_THREAD_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def new_thread_id() -> str:
    return uuid.uuid4().hex


def thread_from_cookie(request: Request) -> str | None:
    """The cookie's thread id, or None when missing or malformed."""
    value = request.cookies.get(THREAD_COOKIE)
    if value and _THREAD_RE.match(value):
        return value
    return None
