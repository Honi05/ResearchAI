"""Offline loading of `Paper` records from JSON Lines (one `Paper.model_dump_json()` per line).

Used by `radar kb load` to seed a knowledge base from the committed frozen corpus
(`eval/corpus.jsonl`) without touching the arXiv API. The whole file is parsed and
validated before anything is written, so a bad record never leaves a half-loaded KB.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import ValidationError

from radar.kb.store import KnowledgeBase
from radar.models import Paper, UpsertResult


class PaperLineError(ValueError):
    """A line in a JSONL file is not a valid `Paper` record."""

    def __init__(self, path: Path, line_no: int, detail: str) -> None:
        super().__init__(f"{path}:{line_no}: invalid paper record: {detail}")
        self.path = path
        self.line_no = line_no


def read_papers_jsonl(path: Path) -> list[Paper]:
    """Parse every non-blank line of `path` into a `Paper`.

    Tolerates a UTF-8 BOM and CRLF line endings (Windows checkouts). Raises
    `FileNotFoundError` if the file is missing and `PaperLineError` on the first
    invalid line (1-based line number).
    """
    papers: list[Paper] = []
    with path.open("r", encoding="utf-8-sig", newline=None) as fh:
        for line_no, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                papers.append(Paper.model_validate_json(line))
            except ValidationError as exc:
                first = exc.errors()[0]
                loc = ".".join(str(part) for part in first.get("loc", ()))
                detail = f"{loc}: {first['msg']}" if loc else str(first["msg"])
                raise PaperLineError(path, line_no, detail) from exc
    return papers


def upsert_batched(
    kb: KnowledgeBase, papers: list[Paper], *, batch_size: int = 500
) -> UpsertResult:
    """Upsert already-validated `papers` in batches (one transaction per batch)."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    inserted = 0
    updated = 0
    for start in range(0, len(papers), batch_size):
        result = kb.upsert_papers(papers[start : start + batch_size])
        inserted += result.inserted
        updated += result.updated
    return UpsertResult(inserted=inserted, updated=updated)


def load_jsonl(kb: KnowledgeBase, path: Path, *, batch_size: int = 500) -> UpsertResult:
    """Validate all records in `path`, then upsert them into `kb` in batches.

    Re-loading the same file is idempotent: existing ids are counted as `updated`.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    return upsert_batched(kb, read_papers_jsonl(path), batch_size=batch_size)
