"""Okapi BM25 scoring primitives (pure functions, no I/O)."""

from __future__ import annotations

import math

K1 = 1.5
B = 0.75


def idf(n_docs: int, df: int) -> float:
    """BM25 IDF with the +1 inside the log so it is always >= 0.

    ``idf = ln(1 + (N - df + 0.5) / (df + 0.5))``
    """
    if n_docs < 0 or df < 0:
        raise ValueError("n_docs and df must be non-negative")
    return math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))


def term_score(
    tf: int,
    doc_len: int,
    avg_doc_len: float,
    idf_value: float,
    k1: float = K1,
    b: float = B,
) -> float:
    """Contribution of one query term to one document's BM25 score.

    ``idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * doc_len / avg_doc_len))``.
    ``avg_doc_len <= 0`` (empty index) is treated as "document has average length".
    """
    if tf <= 0:
        return 0.0
    length_ratio = doc_len / avg_doc_len if avg_doc_len > 0 else 1.0
    norm = k1 * (1.0 - b + b * length_ratio)
    return idf_value * (tf * (k1 + 1.0)) / (tf + norm)
