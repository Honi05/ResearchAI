"""Deterministic citation handling (normalisation + validation against retrieved ids)."""

from __future__ import annotations

import re
from collections.abc import Iterable

_PREFIX_RE = re.compile(r"^(?:arxiv:|https?://arxiv\.org/(?:abs|pdf)/)", re.IGNORECASE)
_VERSION_RE = re.compile(r"v\d+$")
ARXIV_ID_RE = re.compile(r"\b(\d{4}\.\d{4,5}|[a-z-]+(?:\.[A-Z]{2})?/\d{7})(?:v\d+)?\b")


def normalize_id(raw: str) -> str:
    """``"arXiv:2401.01234v2"`` / ``"[2401.01234]"`` / abs URL -> ``"2401.01234"``."""
    value = raw.strip().strip("[]()<>.,;").strip()
    value = _PREFIX_RE.sub("", value)
    value = value.removesuffix(".pdf")
    return _VERSION_RE.sub("", value)


def find_arxiv_ids(text: str) -> list[str]:
    """All arXiv ids mentioned in ``text`` (normalised, in order, de-duplicated)."""
    seen: dict[str, None] = {}
    for match in ARXIV_ID_RE.finditer(text):
        seen.setdefault(normalize_id(match.group(1)), None)
    return list(seen)


def check_citations(
    citations: Iterable[str], allowed: Iterable[str]
) -> tuple[list[str], list[str]]:
    """Split citations into ``(kept, flagged)``; flagged ones were never retrieved/fetched."""
    allowed_set = {normalize_id(a) for a in allowed}
    kept: list[str] = []
    flagged: list[str] = []
    for citation in citations:
        cid = normalize_id(citation)
        if not cid:
            continue
        target = kept if cid in allowed_set else flagged
        if cid not in target:
            target.append(cid)
    return kept, flagged


_BRACKET_RE = re.compile(r"[ \t]*\[([^\[\]\n]+)\]")


def strip_citations(text: str, ids: Iterable[str]) -> str:
    """Remove inline ``[id]`` markers for ``ids`` from ``text``; other text is untouched.

    ``[A, B]`` with only ``B`` in ``ids`` becomes ``[A]``; a marker left empty is dropped
    together with the whitespace before it.
    """
    drop = {normalize_id(i) for i in ids}
    if not drop:
        return text

    def replace(match: re.Match[str]) -> str:
        parts = [p.strip() for p in re.split(r"[,;]", match.group(1))]
        kept = [p for p in parts if normalize_id(p) not in drop]
        if len(kept) == len(parts):
            return match.group(0)
        if not kept:
            return ""
        prefix = match.group(0)[: match.start(1) - match.start(0) - 1]
        return f"{prefix}[{', '.join(kept)}]"

    return _BRACKET_RE.sub(replace, text)


def arxiv_url(paper_id: str) -> str:
    return f"https://arxiv.org/abs/{paper_id}"
