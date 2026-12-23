"""Run recording (tracing, not retrieval): the only KB write the graph performs."""

from __future__ import annotations

from typing import Protocol

from radar.kb.store import KnowledgeBase
from radar.models import RunRecord


class RunRecorder(Protocol):
    def record(self, run: RunRecord) -> None: ...


class KBRunRecorder:
    """Persists runs + node timings through ``KnowledgeBase.record_run``."""

    def __init__(self, kb: KnowledgeBase) -> None:
        self.kb = kb

    def record(self, run: RunRecord) -> None:
        self.kb.record_run(run)


class MemoryRunRecorder:
    """Keeps runs in a list (tests, evals dry-runs)."""

    def __init__(self) -> None:
        self.runs: list[RunRecord] = []

    def record(self, run: RunRecord) -> None:
        self.runs.append(run)
