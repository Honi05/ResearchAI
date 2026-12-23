from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from radar.evals.corpus import build_eval_db, fetch_corpus, read_corpus, write_corpus
from radar.kb.store import KnowledgeBase
from radar.models import Paper
from radar.testing.fakes import sample_paper


def _dated(paper_id: str, day: int) -> Paper:
    ts = datetime(2024, 6, day, 12, tzinfo=UTC)
    return sample_paper(paper_id, f"T {paper_id}", "abstract").model_copy(
        update={"published": ts, "updated": ts}
    )


def test_write_corpus_sorts_dedupes_and_strips_ingested_at(tmp_path: Path) -> None:
    stamped = _dated("2406.00002", 3).model_copy(
        update={"ingested_at": datetime(2026, 1, 1, tzinfo=UTC)}
    )
    path = tmp_path / "eval" / "corpus.jsonl"
    assert write_corpus([stamped, _dated("2406.00001", 2), stamped], path) == 2
    lines = path.read_bytes().split(b"\n")
    assert lines[-1] == b"" and b"\r" not in path.read_bytes()
    papers = read_corpus(path)
    assert [p.id for p in papers] == ["2406.00001", "2406.00002"]
    assert all(p.ingested_at is None for p in papers)
    first = path.read_bytes()
    write_corpus(papers, path)
    assert path.read_bytes() == first  # byte-identical re-export


def test_read_corpus_reports_bad_line(tmp_path: Path) -> None:
    path = tmp_path / "c.jsonl"
    path.write_text(
        _dated("2406.00001", 2).model_dump_json() + "\n\n{not json}\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match=r"c.jsonl:3"):
        read_corpus(path)


def test_read_corpus_tolerates_bom(tmp_path: Path) -> None:
    path = tmp_path / "c.jsonl"
    line = _dated("2406.00001", 2).model_dump_json() + "\n"
    path.write_bytes(b"\xef\xbb\xbf" + line.encode("utf-8"))
    assert [p.id for p in read_corpus(path)] == ["2406.00001"]


def test_build_eval_db_recreates_database(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus.jsonl"
    db = tmp_path / "data" / "eval.db"
    write_corpus([_dated("2406.00001", 2), _dated("2406.00002", 3)], corpus)
    with KnowledgeBase(db) as kb:  # stale paper that is not in the corpus
        kb.upsert_papers([_dated("2406.09999", 4)])
    assert build_eval_db(corpus, db, batch_size=1) == 2
    with KnowledgeBase(db) as kb:
        assert sorted(p.id for p in kb.all_papers()) == ["2406.00001", "2406.00002"]


class PagedClient:
    def __init__(self, pages: dict[str, list[list[Paper]]]) -> None:
        self.pages = pages
        self.calls: list[tuple[str, int, int]] = []

    async def fetch_page(self, search_query: str, *, start: int, max_results: int) -> list[Paper]:
        self.calls.append((search_query, start, max_results))
        category = "cs.AI" if "cs.AI" in search_query else "cs.CL"
        index = start // 2
        pages = self.pages[category]
        return pages[index][:max_results] if index < len(pages) else []


async def test_fetch_corpus_pages_filters_window_and_dedupes() -> None:
    shared = _dated("2406.00003", 5)
    client = PagedClient(
        {
            "cs.AI": [[_dated("2406.00001", 2), shared], [_dated("2405.99999", 20)]],
            "cs.CL": [
                [shared, _dated("2406.00004", 14)],
                [_dated("2406.00005", 6), _dated("2406.00006", 7)],
            ],
        }
    )
    papers = await fetch_corpus(
        client,
        start=date(2024, 6, 1),
        end=date(2024, 6, 14),
        per_category=3,
        page_size=2,  # type: ignore[arg-type]
    )
    assert sorted(p.id for p in papers) == ["2406.00001", "2406.00003", "2406.00004", "2406.00005"]
    cl_calls = [c for c in client.calls if "cs.CL" in c[0]]
    assert [(c[1], c[2]) for c in cl_calls] == [(0, 2), (2, 1)]
