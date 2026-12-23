from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from radar.evals.pricing import Price, estimate_cost, load_prices, price_for
from radar.evals.report import (
    CostRow,
    EvalReport,
    NodeStats,
    OpsSummary,
    load_report,
    render_comparison,
    render_markdown,
    write_report,
)
from radar.evals.thresholds import (
    compute_threshold,
    load_thresholds,
    thresholds_from_report,
    write_thresholds,
)

NOW = datetime(2026, 12, 23, 10, 30, tzinfo=UTC)


def _retrieval_report() -> EvalReport:
    return EvalReport(
        eval_id="r1",
        created_at=NOW,
        kind="retrieval",
        corpus_size=1900,
        golden_size=40,
        metrics={"recall@5": 0.62, "mrr": 0.5, "ndcg@5": 0.55},
        by_type={"topic": {"recall@5": 0.4}},
        retrieval={
            "bm25": {"recall@5": 0.62, "mrr": 0.5, "ndcg@5": 0.55},
            "fts5": {"recall@5": 0.57, "mrr": 0.45, "ndcg@5": 0.5},
        },
    )


def _full_report() -> EvalReport:
    return EvalReport(
        eval_id="f1",
        created_at=NOW,
        kind="full",
        variant="graph",
        model="anthropic:claude-x",
        judge_model="claude-code:sonnet",
        corpus_size=1900,
        golden_size=2,
        metrics={
            "recall@5": 0.7,
            "routing_accuracy": 0.9,
            "correctness": 0.8,
            "faithfulness": 0.85,
        },
        by_type={"single-fact": {"recall@5": 1.0, "correctness": 1.0}},
        ops=OpsSummary(
            n_runs=2,
            p50_ms=4200.0,
            p95_ms=9100.0,
            mean_llm_ms=3000.0,
            mean_tool_ms=40.0,
            nodes={"route": NodeStats(count=2, mean_ms=800.0, p95_ms=900.0)},
            tokens_in=5000,
            tokens_out=800,
            retry_rate=0.5,
            error_rate=0.0,
        ),
        costs=[
            CostRow(
                role="answer",
                model="anthropic:claude-x",
                tokens_in=5000,
                tokens_out=800,
                cost_usd=0.027,
            ),
            CostRow(
                role="judge",
                model="claude-code:sonnet",
                tokens_in=3000,
                tokens_out=300,
                cost_usd=None,
            ),
        ],
        rubric="correctness (0.0-1.0) ...",
        items=[
            {
                "question_id": "q1",
                "type": "single-fact",
                "scores": {"recall@5": 1.0},
                "error": None,
            },
            {
                "question_id": "q2",
                "type": "topic",
                "scores": {"recall@5": 0.4},
                "error": "boom | bad",
            },
        ],
    )


def test_render_markdown_full_report_sections() -> None:
    md = render_markdown(_full_report())
    assert md.startswith("# Full eval `f1`")
    for heading in (
        "## Headline metrics",
        "## By question type",
        "## Latency and tokens",
        "### Per-node latency",
        "## Estimated cost",
        "## Judge rubric",
        "## Per item",
    ):
        assert heading in md
    assert "| routing_accuracy | 0.900 |" in md
    assert "| 2 | 4,200 | 9,100 |" in md
    assert "$0.0270" in md and "| judge | claude-code:sonnet | 3000 | 300 | n/a |" in md
    assert "50%" in md  # retry rate


def test_render_markdown_escapes_pipes_in_cells() -> None:
    md = render_markdown(_full_report())
    assert "boom \\| bad" in md


def test_render_markdown_retrieval_report() -> None:
    md = render_markdown(_retrieval_report())
    assert "## Retrieval systems" in md
    assert "| bm25 | 0.620 | 0.500 | 0.550 |" in md
    assert "## Latency" not in md and "## Judge rubric" not in md


def test_write_and_load_report_round_trip(tmp_path: Path) -> None:
    md_path, json_path = write_report(_full_report(), tmp_path / "reports", now=NOW)
    assert md_path.name == "20261223T103000Z.md" and json_path.name == "20261223T103000Z.json"
    md2, _ = write_report(_full_report(), tmp_path / "reports", now=NOW)
    assert md2.name == "20261223T103000Z-1.md"  # never overwrites
    assert load_report(md_path) == _full_report()
    assert load_report(json_path) == _full_report()


def test_render_comparison_rows_per_system_and_variant() -> None:
    table = render_comparison([("base", _retrieval_report()), ("graph-x", _full_report())])
    lines = table.strip().splitlines()
    assert lines[0].startswith("| Report | Kind | Variant | Model | recall@5 |")
    assert len(lines) == 2 + 3
    assert lines[2].startswith("| base (bm25) | retrieval |")
    assert "| graph-x | full | graph | anthropic:claude-x | 0.700 |" in lines[4]
    assert lines[4].rstrip().endswith("| 4,200 | 9,100 | $0.0270 |")


def test_pricing(tmp_path: Path) -> None:
    path = tmp_path / "prices.yaml"
    path.write_text(
        "ollama:*: {input: 0, output: 0}\nopenai:gpt-x: {input: 1.0, output: 4.0}\n",
        encoding="utf-8",
    )
    prices = load_prices(path)
    assert price_for("ollama:llama3.1", prices) == Price(input=0, output=0)
    assert estimate_cost("openai:gpt-x", 1_000_000, 500_000, prices) == pytest.approx(3.0)
    assert estimate_cost("anthropic:unknown", 10, 10, prices) is None
    assert load_prices(tmp_path / "missing.yaml") == {}


@pytest.mark.parametrize(
    ("baseline", "expected"), [(0.62, 0.57), (0.625, 0.57), (0.57, 0.52), (0.03, 0.0), (1.0, 0.95)]
)
def test_compute_threshold(baseline: float, expected: float) -> None:
    assert compute_threshold(baseline) == pytest.approx(expected)


def test_thresholds_round_trip(tmp_path: Path) -> None:
    data = thresholds_from_report(_retrieval_report())
    assert data["retrieval"]["bm25"]["recall@5"] == pytest.approx(0.57)
    path = tmp_path / "eval" / "thresholds.yaml"
    write_thresholds(data, path)
    assert path.read_text(encoding="utf-8").startswith("# Retrieval regression gate")
    assert load_thresholds(path) == data
    with pytest.raises(ValueError, match="retrieval-only"):
        thresholds_from_report(_full_report())
