"""SQLite FTS5 reference ranker, used ONLY in tests/evals to sanity-check our own BM25."""

from __future__ import annotations

import re
import sqlite3
import unicodedata
from collections.abc import Iterable

from radar.kb.tokenizer import STOPWORDS
from radar.models import Paper

_WORD_RE = re.compile(r"[^\W_]+")


class FTS5Baseline:
    """In-memory FTS5 index over title + abstract, ranked by FTS5's bm25() (title weight 2.0)."""

    def __init__(self, papers: Iterable[Paper]) -> None:
        self._conn = sqlite3.connect(":memory:", check_same_thread=False)
        self._conn.execute(
            "CREATE VIRTUAL TABLE docs USING fts5("
            "id UNINDEXED, title, abstract, tokenize = 'porter unicode61')"
        )
        self._conn.executemany(
            "INSERT INTO docs (id, title, abstract) VALUES (?, ?, ?)",
            ((p.id, p.title, p.abstract) for p in papers),
        )
        self._conn.commit()

    def search(self, query: str, k: int = 5) -> list[str]:
        """Ids of the top-k documents matching ANY query word (OR semantics, like our BM25)."""
        if k < 1:
            return []
        words = [
            w
            for w in _WORD_RE.findall(unicodedata.normalize("NFKC", query).lower())
            if w not in STOPWORDS
        ]
        if not words:
            return []
        match = " OR ".join(f'"{w}"' for w in dict.fromkeys(words))
        rows = self._conn.execute(
            # bm25() returns lower = better; weights are per column: id, title, abstract.
            "SELECT id FROM docs WHERE docs MATCH ? ORDER BY bm25(docs, 0.0, 2.0, 1.0), id LIMIT ?",
            (match, k),
        ).fetchall()
        return [row[0] for row in rows]

    def close(self) -> None:
        self._conn.close()
