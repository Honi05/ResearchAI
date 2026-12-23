from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from radar.kb.jsonl import PaperLineError, load_jsonl, read_papers_jsonl
from radar.kb.store import KnowledgeBase
from radar.models import Paper


def _paper(i: int) -> Paper:
    ts = datetime(2026, 1, 1 + i, tzinfo=UTC)
    return Paper(
        id=f"2601.{i:05d}",
        title=f"Paper {i} about retrieval augmented generation",
        abstract=f"Abstract {i}: we study BM25 ranking for scientific search.",
        authors=["A. Author"],
        categories=["cs.CL"],
        published=ts,
        updated=ts,
    )


def _write(path: Path, lines: list[str], *, newline: str = "\n", bom: bool = False) -> Path:
    text = newline.join(lines) + newline
    path.write_bytes((b"\xef\xbb\xbf" if bom else b"") + text.encode("utf-8"))
    return path


def test_read_skips_blank_lines_and_tolerates_crlf_and_bom(tmp_path: Path) -> None:
    lines = [_paper(1).model_dump_json(), "", "   ", _paper(2).model_dump_json()]
    path = _write(tmp_path / "c.jsonl", lines, newline="\r\n", bom=True)
    papers = read_papers_jsonl(path)
    assert [p.id for p in papers] == ["2601.00001", "2601.00002"]


def test_read_reports_line_number_of_malformed_record(tmp_path: Path) -> None:
    lines = [_paper(1).model_dump_json(), '{"id": "x", "title": "missing fields"}', "not json"]
    path = _write(tmp_path / "bad.jsonl", lines)
    with pytest.raises(PaperLineError) as info:
        read_papers_jsonl(path)
    assert info.value.line_no == 2
    assert str(info.value).startswith(f"{path}:2: invalid paper record:")


def test_read_missing_file_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        read_papers_jsonl(tmp_path / "nope.jsonl")


def test_load_upserts_in_batches_and_is_idempotent(tmp_path: Path) -> None:
    path = _write(tmp_path / "c.jsonl", [_paper(i).model_dump_json() for i in range(1, 8)])
    with KnowledgeBase(tmp_path / "radar.db") as kb:
        first = load_jsonl(kb, path, batch_size=3)
        assert (first.inserted, first.updated) == (7, 0)
        second = load_jsonl(kb, path, batch_size=3)
        assert (second.inserted, second.updated) == (0, 7)
        assert kb.stats().doc_count == 7


def test_load_writes_nothing_when_any_line_is_invalid(tmp_path: Path) -> None:
    lines = [_paper(1).model_dump_json(), _paper(2).model_dump_json(), "{broken"]
    path = _write(tmp_path / "c.jsonl", lines)
    with KnowledgeBase(tmp_path / "radar.db") as kb:
        with pytest.raises(PaperLineError):
            load_jsonl(kb, path, batch_size=1)
        assert kb.stats().doc_count == 0


def test_load_rejects_non_positive_batch_size(tmp_path: Path) -> None:
    path = _write(tmp_path / "c.jsonl", [_paper(1).model_dump_json()])
    with KnowledgeBase(tmp_path / "radar.db") as kb, pytest.raises(ValueError):
        load_jsonl(kb, path, batch_size=0)
