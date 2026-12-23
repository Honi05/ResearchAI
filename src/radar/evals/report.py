"""Eval report model, markdown/json writers and cross-report comparison."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from radar.evals.metrics import (
    CITATION_VALIDITY,
    CORRECTNESS,
    FAITHFULNESS,
    MRR,
    NDCG_AT_5,
    RECALL_AT_5,
    REFUSAL,
    ROUTING,
)
from radar.models import Variant

HEADLINE_METRICS: tuple[str, ...] = (
    RECALL_AT_5,
    MRR,
    NDCG_AT_5,
    ROUTING,
    CITATION_VALIDITY,
    REFUSAL,
    CORRECTNESS,
    FAITHFULNESS,
)
NA = "n/a"


class NodeStats(BaseModel):
    count: int
    mean_ms: float
    p95_ms: float


class OpsSummary(BaseModel):
    n_runs: int
    p50_ms: float
    p95_ms: float
    mean_llm_ms: float
    mean_tool_ms: float
    nodes: dict[str, NodeStats] = Field(default_factory=dict)
    tokens_in: int = 0
    tokens_out: int = 0
    # graph: share of runs with a `rewrite` step; react: share with >1 `tools` step.
    # The two are not comparable.
    retry_rate: float = 0.0
    error_rate: float = 0.0


class CostRow(BaseModel):
    role: Literal["answer", "judge", "planner"]
    model: str
    tokens_in: int
    tokens_out: int
    cost_usd: float | None


class EvalReport(BaseModel):
    eval_id: str
    created_at: datetime
    kind: Literal["retrieval", "full"]
    variant: Variant | None = None
    model: str | None = None
    judge_model: str | None = None
    corpus_size: int
    golden_size: int
    metrics: dict[str, float] = Field(default_factory=dict)
    by_type: dict[str, dict[str, float]] = Field(default_factory=dict)
    retrieval: dict[str, dict[str, float]] = Field(default_factory=dict)
    ops: OpsSummary | None = None
    costs: list[CostRow] = Field(default_factory=list)
    rubric: str | None = None
    items: list[dict[str, Any]] = Field(default_factory=list)


def _fmt(value: float | None, kind: str = "score") -> str:
    if value is None:
        return NA
    if kind == "ms":
        return f"{value:,.0f}"
    if kind == "usd":
        return f"${value:.4f}"
    if kind == "pct":
        return f"{value:.0%}"
    return f"{value:.3f}"


def _cell(text: str) -> str:
    return " ".join(text.replace("|", "\\|").splitlines())


def _table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(_cell(c) for c in row) + " |" for row in rows]
    return out


def render_markdown(report: EvalReport) -> str:
    title = "Retrieval eval" if report.kind == "retrieval" else "Full eval"
    lines = [f"# {title} `{report.eval_id}`", ""]
    meta = [
        ("Created", report.created_at.isoformat(timespec="seconds")),
        ("Variant", report.variant or NA),
        ("Model", report.model or NA),
        ("Judge model", report.judge_model or NA),
        ("Corpus size", str(report.corpus_size)),
        ("Golden items", str(report.golden_size)),
    ]
    lines += [f"- **{k}:** {v}" for k, v in meta] + [""]

    if report.retrieval:
        lines += ["## Retrieval systems", ""]
        lines += [
            *_table(
                ["System", "recall@5", "MRR", "nDCG@5"],
                [
                    [name, _fmt(m.get(RECALL_AT_5)), _fmt(m.get(MRR)), _fmt(m.get(NDCG_AT_5))]
                    for name, m in report.retrieval.items()
                ],
            ),
            "",
        ]

    present = [m for m in HEADLINE_METRICS if m in report.metrics]
    if present:
        lines += ["## Headline metrics", ""]
        lines += _table(["Metric", "Score"], [[m, _fmt(report.metrics[m])] for m in present])
        lines += [""]

    if report.by_type:
        cols = [m for m in HEADLINE_METRICS if any(m in v for v in report.by_type.values())]
        lines += ["## By question type", ""]
        lines += [
            *_table(
                ["Type", *cols],
                [[t, *(_fmt(v.get(c)) for c in cols)] for t, v in report.by_type.items()],
            ),
            "",
        ]

    if report.ops is not None:
        ops = report.ops
        lines += ["## Latency and tokens", ""]
        lines += [
            *_table(
                [
                    "Runs",
                    "p50 ms",
                    "p95 ms",
                    "LLM ms (mean)",
                    "Tool ms (mean)",
                    "Tokens in",
                    "Tokens out",
                    "Retry rate",
                    "Error rate",
                ],
                [
                    [
                        str(ops.n_runs),
                        _fmt(ops.p50_ms, "ms"),
                        _fmt(ops.p95_ms, "ms"),
                        _fmt(ops.mean_llm_ms, "ms"),
                        _fmt(ops.mean_tool_ms, "ms"),
                        str(ops.tokens_in),
                        str(ops.tokens_out),
                        _fmt(ops.retry_rate, "pct"),
                        _fmt(ops.error_rate, "pct"),
                    ]
                ],
            ),
            "",
        ]
        if ops.nodes:
            lines += ["### Per-node latency", ""]
            lines += [
                *_table(
                    ["Node", "Calls", "Mean ms", "p95 ms"],
                    [
                        [n, str(s.count), _fmt(s.mean_ms, "ms"), _fmt(s.p95_ms, "ms")]
                        for n, s in ops.nodes.items()
                    ],
                ),
                "",
            ]

    if report.costs:
        lines += ["## Estimated cost", ""]
        lines += _table(
            ["Role", "Model", "Tokens in", "Tokens out", "Cost (USD)"],
            [
                [c.role, c.model, str(c.tokens_in), str(c.tokens_out), _fmt(c.cost_usd, "usd")]
                for c in report.costs
            ],
        )
        lines += ["", "_Costs use eval/prices.yaml; n/a = no price configured._", ""]

    if report.rubric:
        lines += ["## Judge rubric", "", "```text", report.rubric, "```", ""]

    if report.items:
        cols = [c for c in HEADLINE_METRICS if any(c in i.get("scores", {}) for i in report.items)]
        lines += ["## Per item", ""]
        lines += [
            *_table(
                ["Id", "Type", *cols, "Error"],
                [
                    [
                        str(i["question_id"]),
                        str(i["type"]),
                        *(_fmt(i.get("scores", {}).get(c)) for c in cols),
                        str(i.get("error") or ""),
                    ]
                    for i in report.items
                ],
            ),
            "",
        ]
    return "\n".join(lines)


def write_report(
    report: EvalReport, reports_dir: Path, *, now: datetime | None = None
) -> tuple[Path, Path]:
    reports_dir.mkdir(parents=True, exist_ok=True)
    stamp = (now or datetime.now(UTC)).strftime("%Y%m%dT%H%M%SZ")
    stem, n = stamp, 1
    while (reports_dir / f"{stem}.json").exists():
        stem = f"{stamp}-{n}"
        n += 1
    md_path, json_path = reports_dir / f"{stem}.md", reports_dir / f"{stem}.json"
    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    return md_path, json_path


def load_report(path: Path) -> EvalReport:
    json_path = path if path.suffix == ".json" else path.with_suffix(".json")
    return EvalReport.model_validate_json(json_path.read_text(encoding="utf-8"))


def comparison_rows(reports: Sequence[tuple[str, EvalReport]]) -> list[list[str]]:
    rows: list[list[str]] = []
    for label, rep in reports:
        if rep.kind == "retrieval":
            for system, m in rep.retrieval.items():
                rows.append(
                    [
                        f"{label} ({system})",
                        "retrieval",
                        NA,
                        NA,
                        *(_fmt(m.get(c)) for c in HEADLINE_METRICS),
                        NA,
                        NA,
                        NA,
                    ]
                )
            continue
        cost = (
            sum(c.cost_usd for c in rep.costs if c.cost_usd is not None)
            if any(c.cost_usd is not None for c in rep.costs)
            else None
        )
        rows.append(
            [
                label,
                "full",
                rep.variant or NA,
                rep.model or NA,
                *(_fmt(rep.metrics.get(c)) for c in HEADLINE_METRICS),
                _fmt(rep.ops.p50_ms if rep.ops else None, "ms"),
                _fmt(rep.ops.p95_ms if rep.ops else None, "ms"),
                _fmt(cost, "usd"),
            ]
        )
    return rows


def render_comparison(reports: Sequence[tuple[str, EvalReport]]) -> str:
    headers = ["Report", "Kind", "Variant", "Model", *HEADLINE_METRICS, "p50 ms", "p95 ms", "Cost"]
    return "\n".join(_table(headers, comparison_rows(reports))) + "\n"
