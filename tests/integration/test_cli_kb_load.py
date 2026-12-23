from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest
from typer.testing import CliRunner

from radar.cli import app
from radar.kb.store import KnowledgeBase
from radar.models import Paper

runner = CliRunner()


def _corpus(path: Path, n: int) -> Path:
    ts = datetime(2026, 2, 1, tzinfo=UTC)
    lines = [
        Paper(
            id=f"2602.{i:05d}",
            title=f"Title {i}",
            abstract=f"Abstract number {i} on agents.",
            categories=["cs.AI"],
            published=ts,
            updated=ts,
        ).model_dump_json()
        for i in range(n)
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


@pytest.fixture
def db_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    db = tmp_path / "data" / "radar.db"
    monkeypatch.setenv("RADAR_DB_PATH", str(db))
    return db


def test_kb_load_seeds_db_and_reports_counts(tmp_path: Path, db_path: Path) -> None:
    corpus = _corpus(tmp_path / "corpus.jsonl", 5)
    result = runner.invoke(app, ["kb", "load", str(corpus), "--batch-size", "2"])
    assert result.exit_code == 0, result.output
    assert "loaded 5 papers (inserted=5, updated=0)" in result.output
    with KnowledgeBase(db_path) as kb:
        assert kb.stats().doc_count == 5


def test_kb_load_twice_is_idempotent(tmp_path: Path, db_path: Path) -> None:
    corpus = _corpus(tmp_path / "corpus.jsonl", 3)
    assert runner.invoke(app, ["kb", "load", str(corpus)]).exit_code == 0
    result = runner.invoke(app, ["kb", "load", str(corpus)])
    assert result.exit_code == 0, result.output
    assert "inserted=0, updated=3" in result.output


def test_kb_load_missing_file_exits_2_without_traceback(tmp_path: Path, db_path: Path) -> None:
    result = runner.invoke(app, ["kb", "load", str(tmp_path / "missing.jsonl")])
    assert result.exit_code == 2
    assert "not found" in result.output
    assert "Traceback" not in result.output


def test_kb_load_invalid_record_exits_1_with_line_number(tmp_path: Path, db_path: Path) -> None:
    corpus = tmp_path / "bad.jsonl"
    corpus.write_text('{"id": "2602.00001"}\n', encoding="utf-8")
    result = runner.invoke(app, ["kb", "load", str(corpus)])
    assert result.exit_code == 1
    assert f"{corpus}:1: invalid paper record" in result.output


def test_kb_load_bad_input_does_not_create_db(tmp_path: Path, db_path: Path) -> None:
    runner.invoke(app, ["kb", "load", str(tmp_path / "missing.jsonl")])
    bad = tmp_path / "bad.jsonl"
    bad.write_text("{nope\n", encoding="utf-8")
    runner.invoke(app, ["kb", "load", str(bad)])
    assert not db_path.exists()


def test_kb_load_undecodable_file_exits_1(tmp_path: Path, db_path: Path) -> None:
    bad = tmp_path / "bin.jsonl"
    bad.write_bytes(b"\xff\xfe\x00garbage\xff\n")
    result = runner.invoke(app, ["kb", "load", str(bad)])
    assert result.exit_code == 1
    assert "Traceback" not in result.output
    assert not db_path.exists()
