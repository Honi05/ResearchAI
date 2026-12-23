"""CI retrieval gate thresholds (eval/thresholds.yaml)."""

from __future__ import annotations

import math
from pathlib import Path

import yaml

from radar.evals.report import EvalReport

DEFAULT_THRESHOLDS_PATH = Path("eval/thresholds.yaml")
HEADER = (
    "# Retrieval regression gate (tests/integration/test_retrieval_gate.py).\n"
    "# Set by `radar eval set-threshold REPORT`: floor(baseline * 100 - 5) / 100.\n"
)


def compute_threshold(baseline: float) -> float:
    """Five points below the baseline, rounded down to two decimals, never negative."""
    points = round(baseline * 100, 6)  # 0.57 * 100 == 56.99999999999999
    return max(0.0, math.floor(points - 5) / 100)


def thresholds_from_report(report: EvalReport) -> dict[str, dict[str, dict[str, float]]]:
    if report.kind != "retrieval":
        raise ValueError("thresholds are set from a retrieval-only report")
    return {
        "retrieval": {
            system: {metric: compute_threshold(value) for metric, value in metrics.items()}
            for system, metrics in report.retrieval.items()
            if system in ("bm25", "fts5")
        }
    }


def write_thresholds(data: dict[str, dict[str, dict[str, float]]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(HEADER + yaml.safe_dump(data, sort_keys=True), encoding="utf-8")


def load_thresholds(path: Path = DEFAULT_THRESHOLDS_PATH) -> dict[str, dict[str, dict[str, float]]]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "retrieval" not in raw:
        raise ValueError(f"{path}: expected a mapping with a 'retrieval' key")
    return {
        "retrieval": {s: {m: float(v) for m, v in ms.items()} for s, ms in raw["retrieval"].items()}
    }
