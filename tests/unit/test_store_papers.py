import sqlite3
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from radar.kb.store import KnowledgeBase
from radar.models import Paper

PaperFactory = Callable[..., Paper]


def _rows(db: Path, sql: str, params: tuple[Any, ...] = ()) -> list[tuple[Any, ...]]:
    with closing(sqlite3.connect(db)) as conn:
        return conn.execute(sql, params).fetchall()


def _index_snapshot(db: Path) -> tuple[list[tuple[Any, ...]], ...]:
    return (
        _rows(db, "SELECT term, df FROM terms ORDER BY term"),
        _rows(db, "SELECT term, doc_id, tf FROM postings ORDER BY term, doc_id"),
        _rows(db, "SELECT doc_id, length FROM doc_stats ORDER BY doc_id"),
        _rows(db, "SELECT key, value FROM kb_meta WHERE key != 'schema_version' ORDER BY key"),
    )


class TestLifecycle:
    def test_creates_parent_directories_and_schema(self, tmp_path: Path) -> None:
        db = tmp_path / "nested" / "dir" / "radar.db"
        with KnowledgeBase(db) as kb:
            assert kb.stats().doc_count == 0
        assert db.exists()
        assert _rows(db, "SELECT value FROM kb_meta WHERE key = 'schema_version'") == [("1",)]

    def test_uses_wal_journal(self, tmp_path: Path) -> None:
        db = tmp_path / "radar.db"
        with KnowledgeBase(db):
            assert _rows(db, "PRAGMA journal_mode") == [("wal",)]

    def test_reopening_existing_db_keeps_data(
        self, tmp_path: Path, make_paper: PaperFactory
    ) -> None:
        db = tmp_path / "radar.db"
        with KnowledgeBase(db) as kb:
            kb.upsert_papers([make_paper(id="2401.00001")])
        with KnowledgeBase(db) as kb:
            assert kb.get("2401.00001") is not None

    def test_in_memory_database_supported(self, make_paper: PaperFactory) -> None:
        with KnowledgeBase(":memory:") as kb:
            kb.upsert_papers([make_paper()])
            assert kb.stats().doc_count == 1


class TestUpsert:
    def test_insert_then_get_roundtrip(
        self, tmp_kb: KnowledgeBase, make_paper: PaperFactory
    ) -> None:
        paper = make_paper(authors=["A", "B"], categories=["cs.AI", "cs.CL"])
        assert tmp_kb.upsert_papers([paper]).model_dump() == {"inserted": 1, "updated": 0}
        got = tmp_kb.get(paper.id)
        assert got is not None
        assert got.model_dump(exclude={"ingested_at"}) == paper.model_dump(exclude={"ingested_at"})
        assert got.ingested_at is not None and got.ingested_at.tzinfo is not None

    def test_get_missing_returns_none(self, tmp_kb: KnowledgeBase) -> None:
        assert tmp_kb.get("9999.99999") is None

    def test_empty_batch_is_noop(self, tmp_kb: KnowledgeBase) -> None:
        assert tmp_kb.upsert_papers([]).model_dump() == {"inserted": 0, "updated": 0}

    def test_title_counts_twice(self, tmp_path: Path, make_paper: PaperFactory) -> None:
        db = tmp_path / "radar.db"
        with KnowledgeBase(db) as kb:
            kb.upsert_papers([make_paper(id="x1", title="alpha", abstract="alpha beta")])
        assert _rows(db, "SELECT term, tf FROM postings ORDER BY term") == [
            ("alpha", 3),
            ("beta", 1),
        ]
        assert _rows(db, "SELECT length FROM doc_stats") == [(4,)]

    def test_df_and_meta_bookkeeping(self, tmp_path: Path, make_paper: PaperFactory) -> None:
        db = tmp_path / "radar.db"
        with KnowledgeBase(db) as kb:
            kb.upsert_papers(
                [
                    make_paper(id="d1", title="alpha", abstract="beta"),
                    make_paper(id="d2", title="gamma", abstract="alpha beta beta"),
                ]
            )
            assert _rows(db, "SELECT term, df FROM terms ORDER BY term") == [
                ("alpha", 2),
                ("beta", 2),
                ("gamma", 1),
            ]
            # Re-ingest d1 with different text: alpha/beta lose d1, zeta gains it.
            result = kb.upsert_papers([make_paper(id="d1", title="zeta", abstract="zeta")])
            assert result.model_dump() == {"inserted": 0, "updated": 1}
            assert _rows(db, "SELECT term, df FROM terms ORDER BY term") == [
                ("alpha", 1),
                ("beta", 1),
                ("gamma", 1),
                ("zeta", 1),
            ]
            assert _rows(db, "SELECT term FROM postings WHERE doc_id = 'd1'") == [("zeta",)]
            stats = kb.stats()
            assert stats.doc_count == 2
            assert stats.avg_doc_len == pytest.approx((3 + 5) / 2)

    def test_terms_with_zero_df_are_removed(self, tmp_path: Path, make_paper: PaperFactory) -> None:
        db = tmp_path / "radar.db"
        with KnowledgeBase(db) as kb:
            kb.upsert_papers([make_paper(id="d1", title="unique", abstract="words here")])
            kb.upsert_papers([make_paper(id="d1", title="fresh", abstract="stuff")])
        assert _rows(db, "SELECT term FROM terms ORDER BY term") == [("fresh",), ("stuff",)]

    def test_reingest_identical_batch_is_idempotent(
        self, tmp_path: Path, small_corpus: list[Paper]
    ) -> None:
        db = tmp_path / "radar.db"
        with KnowledgeBase(db) as kb:
            first = kb.upsert_papers(small_corpus)
            snapshot = _index_snapshot(db)
            second = kb.upsert_papers(small_corpus)
            assert first.model_dump() == {"inserted": 20, "updated": 0}
            assert second.model_dump() == {"inserted": 0, "updated": 20}
            assert _index_snapshot(db) == snapshot

    def test_duplicate_ids_in_one_batch_last_wins(
        self, tmp_kb: KnowledgeBase, make_paper: PaperFactory
    ) -> None:
        a = make_paper(id="dup", title="first title")
        b = make_paper(id="dup", title="second title")
        assert tmp_kb.upsert_papers([a, b]).model_dump() == {"inserted": 1, "updated": 0}
        got = tmp_kb.get("dup")
        assert got is not None and got.title == "second title"
        assert tmp_kb.stats().doc_count == 1

    def test_failed_batch_rolls_back_everything(
        self, tmp_kb: KnowledgeBase, make_paper: PaperFactory, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        tmp_kb.upsert_papers([make_paper(id="keep", title="kept")])
        before = tmp_kb.stats()

        def boom(text: str) -> list[str]:
            raise RuntimeError("tokenizer exploded")

        monkeypatch.setattr("radar.kb.store.tokenize", boom)
        with pytest.raises(RuntimeError):
            tmp_kb.upsert_papers([make_paper(id="new"), make_paper(id="keep", title="changed")])
        monkeypatch.undo()
        assert tmp_kb.get("new") is None
        kept = tmp_kb.get("keep")
        assert kept is not None and kept.title == "kept"
        assert tmp_kb.stats() == before

    def test_naive_and_offset_datetimes_are_normalised_to_utc(
        self, tmp_kb: KnowledgeBase, make_paper: PaperFactory
    ) -> None:
        ist = timezone(timedelta(hours=5, minutes=30))
        tmp_kb.upsert_papers(
            [
                make_paper(id="naive", published=datetime(2024, 3, 1, 12, 0)),
                make_paper(id="ist", published=datetime(2024, 3, 1, 5, 30, tzinfo=ist)),
            ]
        )
        naive = tmp_kb.get("naive")
        offset = tmp_kb.get("ist")
        assert naive is not None and offset is not None
        assert naive.published == datetime(2024, 3, 1, 12, 0, tzinfo=UTC)
        assert offset.published == datetime(2024, 3, 1, 0, 0, tzinfo=UTC)
        assert offset.published.utcoffset() == timedelta(0)

    def test_explicit_ingested_at_is_kept(
        self, tmp_kb: KnowledgeBase, make_paper: PaperFactory
    ) -> None:
        when = datetime(2024, 7, 1, 9, 0, tzinfo=UTC)
        tmp_kb.upsert_papers([make_paper(id="p", ingested_at=when)])
        got = tmp_kb.get("p")
        assert got is not None and got.ingested_at == when

    def test_all_papers_yields_every_paper_sorted_by_id(
        self, tmp_kb: KnowledgeBase, small_corpus: list[Paper]
    ) -> None:
        tmp_kb.upsert_papers(list(reversed(small_corpus)))
        ids = [p.id for p in tmp_kb.all_papers()]
        assert ids == sorted(p.id for p in small_corpus)


class TestStats:
    def test_empty_kb(self, tmp_kb: KnowledgeBase) -> None:
        s = tmp_kb.stats()
        assert s.doc_count == 0
        assert s.avg_doc_len == 0.0
        assert s.categories == {}
        assert s.earliest_published is None
        assert s.latest_published is None
        assert s.last_ingest is None

    def test_fixture_corpus(self, tmp_kb: KnowledgeBase, small_corpus: list[Paper]) -> None:
        tmp_kb.upsert_papers(small_corpus)
        s = tmp_kb.stats()
        assert s.doc_count == 20
        assert s.avg_doc_len > 0
        assert s.categories["cs.CL"] == 15
        assert s.categories["cs.CV"] == 1
        assert s.earliest_published == datetime(2024, 4, 2, 12, 0, tzinfo=UTC)
        assert s.latest_published == datetime(2024, 6, 8, 12, 0, tzinfo=UTC)
        assert s.last_ingest is not None


def test_concurrent_writers_and_readers(tmp_kb: KnowledgeBase, make_paper: PaperFactory) -> None:
    batches = [
        [make_paper(id=f"t{b}-{i}", title=f"thread batch {b}") for i in range(10)] for b in range(8)
    ]
    with ThreadPoolExecutor(max_workers=8) as pool:
        writes = [pool.submit(tmp_kb.upsert_papers, batch) for batch in batches]
        reads = [pool.submit(tmp_kb.stats) for _ in range(16)]
        assert sum(f.result().inserted for f in writes) == 80
        for f in reads:
            assert 0 <= f.result().doc_count <= 80
    assert tmp_kb.stats().doc_count == 80
    assert len(list(tmp_kb.all_papers())) == 80
