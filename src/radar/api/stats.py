"""Latency summaries and chart data for the Runs page (pure functions, no I/O)."""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel

from radar.evals.metrics import percentile
from radar.models import RunRecord

__all__ = [
    "ChartData",
    "ChartDataset",
    "NodeSummary",
    "RunsSummary",
    "chart_data",
    "node_order",
    "per_node_ms",
    "percentile",
    "summarize_runs",
]


class NodeSummary(BaseModel):
    node: str
    count: int
    p50_ms: float
    p95_ms: float
    mean_ms: float


class RunsSummary(BaseModel):
    count: int
    error_count: int
    p50_total_ms: float | None
    p95_total_ms: float | None
    mean_llm_ms: float | None
    mean_tool_ms: float | None
    nodes: list[NodeSummary]


class ChartDataset(BaseModel):
    node: str
    data: list[float]


class ChartData(BaseModel):
    labels: list[str]
    run_ids: list[str]
    questions: list[str]
    datasets: list[ChartDataset]


def per_node_ms(run: RunRecord) -> dict[str, float]:
    """Total ms per node for one run (a node may run more than once, e.g. retrieve)."""
    out: dict[str, float] = {}
    for t in run.node_timings:
        out[t.node] = out.get(t.node, 0.0) + t.duration_ms
    return out


def node_order(runs: Sequence[RunRecord]) -> list[str]:
    """Node names in order of first appearance, scanning runs oldest-first."""
    seen: dict[str, None] = {}
    for run in sorted(runs, key=lambda r: r.created_at):
        for t in sorted(run.node_timings, key=lambda t: t.started_at):
            seen.setdefault(t.node, None)
    return list(seen)


def summarize_runs(runs: Sequence[RunRecord]) -> RunsSummary:
    if not runs:
        return RunsSummary(
            count=0,
            error_count=0,
            p50_total_ms=None,
            p95_total_ms=None,
            mean_llm_ms=None,
            mean_tool_ms=None,
            nodes=[],
        )
    totals = [r.total_ms for r in runs]
    per_run = [per_node_ms(r) for r in runs]
    nodes: list[NodeSummary] = []
    for name in node_order(runs):
        values = [m[name] for m in per_run if name in m]
        nodes.append(
            NodeSummary(
                node=name,
                count=len(values),
                p50_ms=percentile(values, 50),
                p95_ms=percentile(values, 95),
                mean_ms=sum(values) / len(values),
            )
        )
    return RunsSummary(
        count=len(runs),
        error_count=sum(1 for r in runs if r.error),
        p50_total_ms=percentile(totals, 50),
        p95_total_ms=percentile(totals, 95),
        mean_llm_ms=sum(r.llm_ms for r in runs) / len(runs),
        mean_tool_ms=sum(r.tool_ms for r in runs) / len(runs),
        nodes=nodes,
    )


def chart_data(runs: Sequence[RunRecord]) -> ChartData:
    """Stacked-bar data: one bar per run (oldest left), one dataset per node."""
    ordered = sorted(runs, key=lambda r: r.created_at)
    per_run = [per_node_ms(r) for r in ordered]
    return ChartData(
        labels=[r.created_at.strftime("%m-%d %H:%M") for r in ordered],
        run_ids=[r.run_id for r in ordered],
        questions=[r.question for r in ordered],
        datasets=[
            ChartDataset(node=name, data=[round(m.get(name, 0.0), 1) for m in per_run])
            for name in node_order(ordered)
        ],
    )
