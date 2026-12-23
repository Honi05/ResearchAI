"""SQLite-backed knowledge base with an own inverted index and BM25 ranking.

This is the only module (with ``migrate.py``) that executes SQL against the radar database.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, date, datetime, time
from pathlib import Path
from types import TracebackType
from typing import Any

from radar.kb.bm25 import idf, term_score
from radar.kb.categories import is_valid_category
from radar.kb.migrate import apply_migrations
from radar.kb.snippet import make_snippet
from radar.kb.tokenizer import tokenize
from radar.models import EvalResult, Hit, KBStats, NodeTiming, Paper, RunRecord, UpsertResult

TITLE_WEIGHT = 2


def _to_db(dt: datetime) -> str:
    """Normalize to UTC ISO-8601 (naive datetimes are assumed to already be UTC)."""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC).isoformat()


def _from_db(value: str) -> datetime:
    return datetime.fromisoformat(value)


def _opt_from_db(value: str | None) -> datetime | None:
    return _from_db(value) if value is not None else None


def _doc_tokens(paper: Paper) -> list[str]:
    return tokenize(paper.title) * TITLE_WEIGHT + tokenize(paper.abstract)


class KnowledgeBase:
    """Papers + inverted index + run/eval records in one SQLite file (WAL mode)."""

    def __init__(self, db_path: Path | str) -> None:
        path = str(db_path)
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        # isolation_level=None: autocommit; every write goes through an explicit transaction.
        self._conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        try:
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA journal_mode = WAL")
            self._conn.execute("PRAGMA foreign_keys = ON")
            self._conn.execute("PRAGMA busy_timeout = 5000")
            with self._lock:
                apply_migrations(self._conn)
        except BaseException:
            self._conn.close()  # e.g. a newer schema: don't leak the connection
            raise

    # -- lifecycle ---------------------------------------------------------------

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> KnowledgeBase:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
            self._conn.execute("COMMIT")

    # -- papers + index ------------------------------------------------------------

    def upsert_papers(self, papers: list[Paper]) -> UpsertResult:
        """Insert or replace papers and (re)index them in one transaction.

        Duplicate ids inside one batch: the last occurrence wins and is counted once.
        """
        latest: dict[str, Paper] = {}
        for paper in papers:
            latest[paper.id] = paper
        if not latest:
            return UpsertResult()
        now = _to_db(datetime.now(UTC))
        inserted = updated = 0
        with self._transaction() as conn:
            for paper in latest.values():
                exists = conn.execute("SELECT 1 FROM papers WHERE id = ?", (paper.id,)).fetchone()
                if exists is not None:
                    self._unindex(conn, paper.id)
                    updated += 1
                else:
                    inserted += 1
                conn.execute(
                    """
                    INSERT INTO papers (id, title, abstract, authors, categories, published,
                                        updated, pdf_url, ingested_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(id) DO UPDATE SET
                        title = excluded.title, abstract = excluded.abstract,
                        authors = excluded.authors, categories = excluded.categories,
                        published = excluded.published, updated = excluded.updated,
                        pdf_url = excluded.pdf_url, ingested_at = excluded.ingested_at
                    """,
                    (
                        paper.id,
                        paper.title,
                        paper.abstract,
                        json.dumps(paper.authors),
                        json.dumps(paper.categories),
                        _to_db(paper.published),
                        _to_db(paper.updated),
                        paper.pdf_url,
                        _to_db(paper.ingested_at) if paper.ingested_at is not None else now,
                    ),
                )
                self._index(conn, paper)
            self._refresh_meta(conn)
        return UpsertResult(inserted=inserted, updated=updated)

    @staticmethod
    def _unindex(conn: sqlite3.Connection, doc_id: str) -> None:
        old_terms = [
            (row[0],)
            for row in conn.execute("SELECT term FROM postings WHERE doc_id = ?", (doc_id,))
        ]
        conn.executemany("UPDATE terms SET df = df - 1 WHERE term = ?", old_terms)
        conn.executemany("DELETE FROM terms WHERE term = ? AND df <= 0", old_terms)
        conn.execute("DELETE FROM postings WHERE doc_id = ?", (doc_id,))
        conn.execute("DELETE FROM doc_stats WHERE doc_id = ?", (doc_id,))

    @staticmethod
    def _index(conn: sqlite3.Connection, paper: Paper) -> None:
        tokens = _doc_tokens(paper)
        counts = Counter(tokens)
        conn.executemany(
            "INSERT INTO postings (term, doc_id, tf) VALUES (?, ?, ?)",
            [(term, paper.id, tf) for term, tf in counts.items()],
        )
        conn.executemany(
            "INSERT INTO terms (term, df) VALUES (?, 1) "
            "ON CONFLICT(term) DO UPDATE SET df = df + 1",
            [(term,) for term in counts],
        )
        conn.execute(
            "INSERT INTO doc_stats (doc_id, length) VALUES (?, ?)", (paper.id, len(tokens))
        )

    @staticmethod
    def _refresh_meta(conn: sqlite3.Connection) -> None:
        doc_count, avg_len = conn.execute(
            "SELECT COUNT(*), COALESCE(AVG(length), 0.0) FROM doc_stats"
        ).fetchone()
        conn.executemany(
            "INSERT INTO kb_meta (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            [("doc_count", str(doc_count)), ("avg_doc_len", repr(float(avg_len)))],
        )

    def _meta_counts(self) -> tuple[int, float]:
        rows = self._conn.execute(
            "SELECT key, value FROM kb_meta WHERE key IN ('doc_count', 'avg_doc_len')"
        ).fetchall()
        meta = {row["key"]: row["value"] for row in rows}
        return int(meta.get("doc_count", "0")), float(meta.get("avg_doc_len", "0"))

    @staticmethod
    def _row_to_paper(row: sqlite3.Row) -> Paper:
        return Paper(
            id=row["id"],
            title=row["title"],
            abstract=row["abstract"],
            authors=json.loads(row["authors"]),
            categories=json.loads(row["categories"]),
            published=_from_db(row["published"]),
            updated=_from_db(row["updated"]),
            pdf_url=row["pdf_url"],
            ingested_at=_from_db(row["ingested_at"]),
        )

    def get(self, paper_id: str) -> Paper | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM papers WHERE id = ?", (paper_id,)).fetchone()
        return self._row_to_paper(row) if row is not None else None

    def all_papers(self) -> Iterator[Paper]:
        """All papers ordered by id (rows are read eagerly, then converted lazily)."""
        with self._lock:
            rows = self._conn.execute("SELECT * FROM papers ORDER BY id").fetchall()
        return (self._row_to_paper(row) for row in rows)

    # -- search ------------------------------------------------------------------------

    def search(
        self,
        query: str,
        k: int = 5,
        *,
        categories: list[str] | None = None,
        since: date | None = None,
    ) -> list[Hit]:
        """BM25 top-k. ``categories``: paper must have at least one (``[]`` = no filter).

        ``since``: papers published on or after that UTC date.
        """
        if k < 1:
            raise ValueError("k must be >= 1")
        if categories:
            bad = [c for c in categories if not is_valid_category(c)]
            if bad:
                raise ValueError(f"invalid arXiv categories: {bad}")
        terms = sorted(set(tokenize(query)))
        if not terms:
            return []
        sql = (
            "SELECT p.doc_id, p.tf, t.df, s.length "
            "FROM postings p "
            "JOIN terms t ON t.term = p.term "
            "JOIN doc_stats s ON s.doc_id = p.doc_id "
            "JOIN papers d ON d.id = p.doc_id "
            "WHERE p.term IN (SELECT value FROM json_each(?))"
        )
        params: list[Any] = [json.dumps(terms)]
        if since is not None:
            sql += " AND d.published >= ?"
            params.append(_to_db(datetime.combine(since, time.min, tzinfo=UTC)))
        if categories:
            sql += (
                " AND EXISTS (SELECT 1 FROM json_each(d.categories) c "
                "WHERE c.value IN (SELECT value FROM json_each(?)))"
            )
            params.append(json.dumps(categories))

        with self._lock:
            n_docs, avg_len = self._meta_counts()
            rows = self._conn.execute(sql, params).fetchall()
            scores: dict[str, float] = {}
            for row in rows:
                contribution = term_score(row["tf"], row["length"], avg_len, idf(n_docs, row["df"]))
                scores[row["doc_id"]] = scores.get(row["doc_id"], 0.0) + contribution
            ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:k]
            if not ranked:
                return []
            ids = [doc_id for doc_id, _ in ranked]
            detail_rows = self._conn.execute(
                "SELECT id, title, abstract, published FROM papers "
                "WHERE id IN (SELECT value FROM json_each(?))",
                (json.dumps(ids),),
            ).fetchall()
        details = {row["id"]: row for row in detail_rows}
        return [
            Hit(
                id=doc_id,
                title=details[doc_id]["title"],
                snippet=make_snippet(details[doc_id]["abstract"], terms),
                score=score,
                published=_from_db(details[doc_id]["published"]),
            )
            for doc_id, score in ranked
        ]

    # -- stats ---------------------------------------------------------------------------

    def stats(self) -> KBStats:
        with self._lock:
            doc_count, avg_len = self._meta_counts()
            cat_rows = self._conn.execute(
                "SELECT c.value AS category, COUNT(*) AS n "
                "FROM papers, json_each(papers.categories) c "
                "GROUP BY c.value ORDER BY c.value"
            ).fetchall()
            span = self._conn.execute(
                "SELECT MIN(published), MAX(published), MAX(ingested_at) FROM papers"
            ).fetchone()
        return KBStats(
            doc_count=doc_count,
            avg_doc_len=avg_len,
            categories={row["category"]: row["n"] for row in cat_rows},
            earliest_published=_opt_from_db(span[0]),
            latest_published=_opt_from_db(span[1]),
            last_ingest=_opt_from_db(span[2]),
        )

    # -- run records -----------------------------------------------------------------------

    def record_run(self, run: RunRecord) -> None:
        """Insert or replace a run and its node timings."""
        with self._transaction() as conn:
            conn.execute("DELETE FROM node_timings WHERE run_id = ?", (run.run_id,))
            conn.execute("DELETE FROM runs WHERE run_id = ?", (run.run_id,))
            conn.execute(
                """
                INSERT INTO runs (run_id, thread_id, variant, question, answer, retrieved_ids,
                                  citations, flagged_citations, intent, model, created_at,
                                  total_ms, llm_ms, tool_ms, tokens_in, tokens_out, error)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run.run_id,
                    run.thread_id,
                    run.variant,
                    run.question,
                    run.answer,
                    json.dumps(run.retrieved_ids),
                    json.dumps(run.citations),
                    json.dumps(run.flagged_citations),
                    run.intent,
                    run.model,
                    _to_db(run.created_at),
                    run.total_ms,
                    run.llm_ms,
                    run.tool_ms,
                    run.tokens_in,
                    run.tokens_out,
                    run.error,
                ),
            )
            conn.executemany(
                "INSERT INTO node_timings (run_id, node, started_at, duration_ms) "
                "VALUES (?, ?, ?, ?)",
                [
                    (run.run_id, t.node, _to_db(t.started_at), t.duration_ms)
                    for t in run.node_timings
                ],
            )

    def _runs_from_rows(self, rows: list[sqlite3.Row]) -> list[RunRecord]:
        if not rows:
            return []
        ids = [row["run_id"] for row in rows]
        timing_rows = self._conn.execute(
            "SELECT run_id, node, started_at, duration_ms FROM node_timings "
            "WHERE run_id IN (SELECT value FROM json_each(?)) ORDER BY started_at, rowid",
            (json.dumps(ids),),
        ).fetchall()
        timings: dict[str, list[NodeTiming]] = {run_id: [] for run_id in ids}
        for t in timing_rows:
            timings[t["run_id"]].append(
                NodeTiming(
                    node=t["node"],
                    started_at=_from_db(t["started_at"]),
                    duration_ms=t["duration_ms"],
                )
            )
        return [
            RunRecord(
                run_id=row["run_id"],
                thread_id=row["thread_id"],
                variant=row["variant"],
                question=row["question"],
                answer=row["answer"],
                retrieved_ids=json.loads(row["retrieved_ids"]),
                citations=json.loads(row["citations"]),
                flagged_citations=json.loads(row["flagged_citations"]),
                intent=row["intent"],
                model=row["model"],
                created_at=_from_db(row["created_at"]),
                total_ms=row["total_ms"],
                llm_ms=row["llm_ms"],
                tool_ms=row["tool_ms"],
                tokens_in=row["tokens_in"],
                tokens_out=row["tokens_out"],
                error=row["error"],
                node_timings=timings[row["run_id"]],
            )
            for row in rows
        ]

    def list_runs(self, limit: int = 50) -> list[RunRecord]:
        """Most recent runs first, with node timings populated."""
        if limit < 1:
            return []
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM runs ORDER BY created_at DESC, run_id DESC LIMIT ?", (limit,)
            ).fetchall()
            return self._runs_from_rows(rows)

    def get_run(self, run_id: str) -> RunRecord | None:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchall()
            runs = self._runs_from_rows(rows)
        return runs[0] if runs else None

    def record_eval_results(self, results: list[EvalResult]) -> None:
        if not results:
            return
        with self._transaction() as conn:
            conn.executemany(
                "INSERT INTO eval_results (eval_id, run_id, question_id, metric, score) "
                "VALUES (?, ?, ?, ?, ?)",
                [(r.eval_id, r.run_id, r.question_id, r.metric, r.score) for r in results],
            )
