"""Frozen eval corpus: fetch from arXiv for a fixed window, JSONL I/O, eval.db build."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from datetime import date
from pathlib import Path

from radar.ingest.arxiv_client import ArxivClient, build_search_query
from radar.kb.store import KnowledgeBase
from radar.models import Paper

log = logging.getLogger(__name__)

DEFAULT_CORPUS_PATH = Path("eval/corpus.jsonl")
DEFAULT_EVAL_DB_PATH = Path("data/eval.db")
CORPUS_CATEGORIES: tuple[str, ...] = ("cs.AI", "cs.CL")
CORPUS_START = date(2024, 6, 1)
CORPUS_END = date(2024, 6, 14)
PER_CATEGORY = 1000


def write_corpus(papers: Iterable[Paper], path: Path) -> int:
    """Write papers sorted by id, one JSON object per line, without ingest timestamps
    (so re-running the export produces a byte-identical file)."""
    unique = {p.id: p.model_copy(update={"ingested_at": None}) for p in papers}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for paper_id in sorted(unique):
            fh.write(unique[paper_id].model_dump_json() + "\n")
    return len(unique)


def read_corpus(path: Path) -> list[Paper]:
    papers: list[Paper] = []
    with path.open(encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                papers.append(Paper.model_validate_json(line))
            except ValueError as exc:
                raise ValueError(f"{path}:{line_no}: invalid paper record: {exc}") from exc
    return papers


def _remove_db(db_path: Path) -> None:
    for suffix in ("", "-wal", "-shm"):
        candidate = db_path.with_name(db_path.name + suffix)
        if candidate.exists():
            candidate.unlink()


def build_eval_db(corpus_path: Path, db_path: Path, *, batch_size: int = 500) -> int:
    """Recreate `db_path` from the corpus. Returns the number of papers indexed."""
    papers = read_corpus(corpus_path)
    _remove_db(db_path)
    with KnowledgeBase(db_path) as kb:
        for start in range(0, len(papers), batch_size):
            kb.upsert_papers(papers[start : start + batch_size])
    return len(papers)


def in_window(paper: Paper, start: date, end: date) -> bool:
    return start <= paper.published.date() <= end


async def fetch_corpus(
    client: ArxivClient,
    *,
    categories: Sequence[str] = CORPUS_CATEGORIES,
    start: date = CORPUS_START,
    end: date = CORPUS_END,
    per_category: int = PER_CATEGORY,
    page_size: int = 100,
) -> list[Paper]:
    """Page through each category for the window; dedupe cross-listed papers by id."""
    collected: dict[str, Paper] = {}
    for category in categories:
        search_query = build_search_query(category=category, since=start, until=end)
        taken = 0
        offset = 0
        # Guard against a server that ignores the date filter: never page past 3x the quota.
        while taken < per_category and offset < per_category * 3:
            size = min(page_size, per_category - taken)
            page = await client.fetch_page(search_query, start=offset, max_results=size)
            if not page:
                break
            offset += len(page)
            for paper in page:
                if in_window(paper, start, end):
                    taken += 1
                    collected.setdefault(paper.id, paper)
            log.info("fetched %s: %d/%d", category, taken, per_category)
        if taken < per_category:
            log.warning(
                "%s: stopped at %d/%d papers in the window (source exhausted or page cap hit)",
                category,
                taken,
                per_category,
            )
    return list(collected.values())
