"""Shared fixtures for all test suites."""

from __future__ import annotations

import itertools
from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from radar.kb.store import KnowledgeBase
from radar.models import Paper

FIXTURES_DIR = Path(__file__).parent / "fixtures"

PaperFactory = Callable[..., Paper]


@pytest.fixture
def make_paper() -> PaperFactory:
    """Factory: ``make_paper(title="...", categories=["cs.AI"])`` -> valid ``Paper``.

    Every call gets a fresh id ``2401.000NN`` and a published date one day later than the last.
    """
    counter = itertools.count(1)

    def _make(**overrides: Any) -> Paper:
        n = next(counter)
        published = datetime(2024, 1, 1, tzinfo=UTC) + timedelta(days=n)
        data: dict[str, Any] = {
            "id": f"2401.{n:05d}",
            "title": f"Synthetic paper number {n}",
            "abstract": "A synthetic abstract about transformers and language models.",
            "authors": ["Ada Lovelace"],
            "categories": ["cs.CL"],
            "published": published,
            "updated": published,
            "pdf_url": f"https://arxiv.org/pdf/2401.{n:05d}",
        }
        data.update(overrides)
        return Paper.model_validate(data)

    return _make


@pytest.fixture
def tmp_kb(tmp_path: Path) -> Iterator[KnowledgeBase]:
    """Empty, migrated KnowledgeBase on a temp file; closed after the test."""
    kb = KnowledgeBase(tmp_path / "radar.db")
    yield kb
    kb.close()


@pytest.fixture
def small_corpus() -> list[Paper]:
    """The 20 synthetic papers in ``tests/fixtures/papers_small.jsonl``."""
    lines = (FIXTURES_DIR / "papers_small.jsonl").read_text(encoding="utf-8").splitlines()
    return [Paper.model_validate_json(line) for line in lines if line.strip()]


@pytest.fixture
def arxiv_feed() -> Callable[[str], str]:
    """Load a recorded arXiv Atom response from tests/fixtures/arxiv/ by file name."""

    def load(name: str) -> str:
        return (FIXTURES_DIR / "arxiv" / name).read_text(encoding="utf-8")

    return load
