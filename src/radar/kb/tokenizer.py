"""Tokenizer shared by indexing and querying.

Pipeline: NFKC normalize -> lowercase -> extract alphanumeric runs (internal ``-``/``.`` allowed)
-> compounds that contain a digit are kept whole (``gpt-4``, ``llama-3``, ``gpt-3.5``, ``1.5``),
other compounds are split on ``-``/``.`` (``self-attention`` -> ``self``, ``attention``)
-> drop stopwords and single letters -> light suffix stemming (words without digits only).
"""

from __future__ import annotations

import re
import unicodedata

# Unicode alphanumeric runs, optionally joined by single '-' or '.' characters.
_CANDIDATE_RE = re.compile(r"[^\W_]+(?:[-.][^\W_]+)*")
_SPLIT_RE = re.compile(r"[-.]")
_VOWELS = frozenset("aeiouy")
# Doubled final consonants that are undoubled after removing -ing/-ed ("running" -> "run").
_UNDOUBLE = frozenset("bdgmnprt")

_STOPWORD_TEXT = """
    a about above after again against all also am an and any are as at be because been
    before being below between both but by can could did do does doing down during each
    few for from further had has have having he her here hers herself him himself his how
    i if in into is it its itself just me more most my myself no nor not of off on once
    only or other our ours ourselves out over own same she should so some such than that
    the their theirs them themselves then there these they this those through to too under
    until up very via was we were what when where which while who whom why will with would
    you your yours yourself yourselves
"""
STOPWORDS: frozenset[str] = frozenset(_STOPWORD_TEXT.split())


def _has_vowel(s: str) -> bool:
    return any(ch in _VOWELS for ch in s)


def stem(token: str) -> str:
    """Light, deterministic suffix stemmer (plural, -ing, -ed, -ly).

    Tokens of length <= 3 and tokens containing digits are returned unchanged.
    """
    if len(token) <= 3 or any(ch.isdigit() for ch in token):
        return token
    t = token
    # Step 1: plurals.
    if t.endswith("sses"):
        t = t[:-2]  # classes -> class
    elif t.endswith("ies") and len(t) > 4:
        t = t[:-3] + "y"  # studies -> study
    elif t.endswith(("ches", "shes", "xes", "zes")):
        t = t[:-2]  # approaches -> approach, boxes -> box
    elif t.endswith("s") and not t.endswith(("ss", "us", "is")):
        t = t[:-1]  # models -> model (but not class / corpus / analysis)
    # Step 2: at most one verbal/adverbial suffix.
    if t.endswith("ied") and len(t) > 4:
        return t[:-3] + "y"  # applied -> apply
    for suffix in ("ing", "ed"):
        if t.endswith(suffix):
            base = t[: -len(suffix)]
            if len(base) >= 3 and _has_vowel(base):
                if len(base) >= 4 and base[-1] == base[-2] and base[-1] in _UNDOUBLE:
                    base = base[:-1]  # embedd -> embed, runn -> run
                t = base
            break
    else:
        if t.endswith("ly") and len(t) - 2 >= 4:
            t = t[:-2]  # efficiently -> efficient
    return t


def _expand(candidate: str) -> list[str]:
    if any(ch.isdigit() for ch in candidate):
        return [candidate]
    return [part for part in _SPLIT_RE.split(candidate) if part]


def tokenize(text: str) -> list[str]:
    """Turn text into index terms (order and duplicates preserved, so callers can count tf)."""
    normalized = unicodedata.normalize("NFKC", text).lower()
    out: list[str] = []
    for match in _CANDIDATE_RE.finditer(normalized):
        for raw in _expand(match.group()):
            if raw in STOPWORDS:
                continue
            if len(raw) == 1 and not raw.isdigit():
                continue
            out.append(stem(raw))
    return out
