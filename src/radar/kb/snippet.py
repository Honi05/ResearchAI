"""Query-aware snippet extraction for search hits."""

from __future__ import annotations

from collections.abc import Collection

from radar.kb.tokenizer import tokenize

SNIPPET_WIDTH = 240
_LEAD_WORDS = 8  # words of context kept before the first matching word


def make_snippet(text: str, query_terms: Collection[str], width: int = SNIPPET_WIDTH) -> str:
    """Return ~``width`` characters of ``text`` starting shortly before the first query match.

    ``query_terms`` are already-tokenized terms (output of ``tokenize``). Whitespace is collapsed.
    ``"... "`` / ``" ..."`` mark text cut at the start / end. No match -> the start of the text.
    """
    words = text.split()
    if not words:
        return ""
    terms = set(query_terms)
    first = next((i for i, w in enumerate(words) if terms.intersection(tokenize(w))), 0)
    start = max(0, first - _LEAD_WORDS)
    picked: list[str] = []
    length = 0
    for word in words[start:]:
        extra = len(word) + (1 if picked else 0)
        if picked and length + extra > width:
            break
        picked.append(word[:width])
        length += extra
    snippet = " ".join(picked)
    if start > 0:
        snippet = "... " + snippet
    if start + len(picked) < len(words):
        snippet += " ..."
    return snippet
