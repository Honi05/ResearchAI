"""Golden question set: schema, YAML load/dump, and corpus validation."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Collection, Iterable
from pathlib import Path
from typing import Any, Literal, get_args

import yaml
from pydantic import BaseModel, Field, ValidationError, model_validator

from radar.models import Filters, Intent

GoldenType = Literal[
    "single-fact", "topic", "filtered", "lookup", "paraphrase", "unanswerable", "out-of-scope"
]
GOLDEN_TYPES: tuple[GoldenType, ...] = get_args(GoldenType)
REFUSAL_TYPES: frozenset[str] = frozenset({"unanswerable", "out-of-scope"})
RETRIEVAL_TYPES: frozenset[str] = frozenset({"single-fact", "topic", "filtered", "paraphrase"})
PAPER_ID_RE = re.compile(r"^(\d{4}\.\d{4,5}|[a-z][a-z-]*(\.[A-Z]{2})?/\d{7})$")


class GoldenError(ValueError):
    """Golden file is malformed or inconsistent."""


class GoldenItem(BaseModel):
    id: str = Field(min_length=1)
    question: str = Field(min_length=3)
    type: GoldenType
    expected_intent: Intent
    expected_ids: list[str] = Field(default_factory=list)
    key_points: list[str] = Field(default_factory=list)
    expected_filters: Filters | None = None
    should_refuse: bool = False

    @model_validator(mode="before")
    @classmethod
    def _default_should_refuse(cls, data: Any) -> Any:
        if isinstance(data, dict) and "should_refuse" not in data:
            data = {**data, "should_refuse": data.get("type") in REFUSAL_TYPES}
        return data

    @model_validator(mode="after")
    def _consistent(self) -> GoldenItem:
        problems: list[str] = []
        refusal = self.type in REFUSAL_TYPES
        bad_ids = [pid for pid in self.expected_ids if not PAPER_ID_RE.match(pid)]
        if bad_ids:
            problems.append(f"expected_ids must be versionless arXiv ids: {', '.join(bad_ids)}")
        if self.should_refuse != refusal:
            problems.append(f"should_refuse must be {refusal} for type {self.type}")
        if refusal and self.expected_ids:
            problems.append("refusal items must have no expected_ids")
        if self.type == "out-of-scope" and self.expected_intent != "out_of_scope":
            problems.append("out-of-scope items need expected_intent out_of_scope")
        if self.type == "unanswerable" and self.expected_intent != "search":
            problems.append("unanswerable items need expected_intent search")
        if self.type in RETRIEVAL_TYPES:
            if self.expected_intent != "search":
                problems.append(f"{self.type} items need expected_intent search")
            if not self.expected_ids:
                problems.append(f"{self.type} items need at least one expected_id")
        if not refusal and not self.key_points:
            problems.append("answerable items need key_points")
        if self.type == "filtered" and (
            self.expected_filters is None
            or not (self.expected_filters.categories or self.expected_filters.since)
        ):
            problems.append("filtered items need expected_filters.categories or .since")
        if self.type == "lookup":
            pid = self.expected_filters.paper_id if self.expected_filters else None
            if self.expected_intent != "lookup" or pid is None or self.expected_ids != [pid]:
                problems.append(
                    "lookup items need expected_intent lookup, expected_filters.paper_id, "
                    "and expected_ids == [paper_id]"
                )
        if problems:
            raise ValueError("; ".join(problems))
        return self

    @property
    def is_retrieval_item(self) -> bool:
        return self.type in RETRIEVAL_TYPES


def parse_golden(raw: Any) -> list[GoldenItem]:
    if not isinstance(raw, list):
        raise GoldenError("golden file must be a YAML list of items")
    items: list[GoldenItem] = []
    errors: list[str] = []
    for index, entry in enumerate(raw):
        try:
            items.append(GoldenItem.model_validate(entry))
        except ValidationError as exc:
            label = entry.get("id", f"#{index}") if isinstance(entry, dict) else f"#{index}"
            errors.append(f"{label}: {exc.errors()[0]['msg']}")
    dupes = [i for i, n in Counter(item.id for item in items).items() if n > 1]
    if dupes:
        errors.append(f"duplicate ids: {', '.join(sorted(dupes))}")
    if errors:
        raise GoldenError("invalid golden set:\n" + "\n".join(errors))
    return items


def load_golden(path: Path) -> list[GoldenItem]:
    with path.open(encoding="utf-8") as fh:
        return parse_golden(yaml.safe_load(fh))


def dump_golden(items: Iterable[GoldenItem], path: Path, *, header: str = "") -> None:
    data = [item.model_dump(mode="json", exclude_defaults=True) for item in items]
    for entry in data:  # keep the explicit flag visible to reviewers
        entry.setdefault("should_refuse", False)
    body = yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=100)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(header + body, encoding="utf-8")


def validate_against_corpus(items: Iterable[GoldenItem], corpus_ids: Collection[str]) -> list[str]:
    """Human-readable problems: expected ids / lookup ids missing from the corpus."""
    errors: list[str] = []
    for item in items:
        missing = [pid for pid in item.expected_ids if pid not in corpus_ids]
        if missing:
            errors.append(f"{item.id}: expected_ids not in corpus: {', '.join(missing)}")
    return errors


def coverage_problems(items: Iterable[GoldenItem], *, min_per_type: int = 3) -> list[str]:
    counts = Counter(item.type for item in items)
    return [
        f"type {t!r} has {counts.get(t, 0)} items (< {min_per_type})"
        for t in GOLDEN_TYPES
        if counts.get(t, 0) < min_per_type
    ]
