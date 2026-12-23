"""arXiv category syntax validation (e.g. ``cs.AI``, ``math``, ``hep-th``, ``q-bio.NC``)."""

from __future__ import annotations

import re

CATEGORY_RE = re.compile(r"^[a-z-]+(\.[A-Za-z-]+)?$")


def is_valid_category(c: str) -> bool:
    """True if ``c`` looks like an arXiv category: lowercase archive, optional ``.Subject``."""
    return bool(CATEGORY_RE.fullmatch(c))
