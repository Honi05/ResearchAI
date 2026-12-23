from datetime import UTC, datetime, timedelta

import pytest

from radar.api.stats import chart_data, node_order, per_node_ms, percentile, summarize_runs
from radar.models import NodeTiming, RunRecord

T0 = datetime(2026, 12, 23, 9, 0, tzinfo=UTC)


def make_run(
    i: int, total: float, nodes: list[tuple[str, float]], error: str | None = None
) -> RunRecord:
    created = T0 + timedelta(minutes=i)
    return RunRecord(
        run_id=f"r{i}",
        thread_id="t",
        variant="graph",
        question=f"question {i}",
        answer="a",
        model="fake:model",
        created_at=created,
        total_ms=total,
        llm_ms=total / 2,
        tool_ms=10.0,
        error=error,
        node_timings=[
            NodeTiming(node=n, started_at=created + timedelta(milliseconds=k), duration_ms=ms)
            for k, (n, ms) in enumerate(nodes)
        ],
    )


def test_percentile_interpolates_linearly() -> None:
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile(list(range(1, 101)), 95) == pytest.approx(95.05)
    assert percentile([7.0], 95) == 7.0
    assert percentile([3, 1, 2], 0) == 1
    assert percentile([3, 1, 2], 100) == 3


def test_percentile_rejects_empty_and_bad_q() -> None:
    with pytest.raises(ValueError):
        percentile([], 50)
    with pytest.raises(ValueError):
        percentile([1.0], 101)


def test_per_node_ms_sums_repeated_nodes() -> None:
    run = make_run(0, 100, [("retrieve", 10), ("rewrite", 5), ("retrieve", 12.5)])
    assert per_node_ms(run) == {"retrieve": 22.5, "rewrite": 5}


def test_node_order_is_first_appearance_oldest_first() -> None:
    newer = make_run(2, 10, [("route", 1), ("fetch_stats", 2)])
    older = make_run(1, 10, [("route", 1), ("plan_query", 2), ("retrieve", 3)])
    assert node_order([newer, older]) == ["route", "plan_query", "retrieve", "fetch_stats"]


def test_summarize_runs_empty() -> None:
    s = summarize_runs([])
    assert s.count == 0
    assert s.p50_total_ms is None
    assert s.nodes == []


def test_summarize_runs_totals_nodes_and_errors() -> None:
    runs = [
        make_run(0, 1000, [("route", 100), ("generate", 800)]),
        make_run(1, 2000, [("route", 300), ("generate", 1500)], error="boom"),
        make_run(2, 3000, [("route", 200)]),
    ]
    s = summarize_runs(runs)
    assert s.count == 3
    assert s.error_count == 1
    assert s.p50_total_ms == 2000
    assert s.p95_total_ms == pytest.approx(2900)
    assert s.mean_tool_ms == 10.0
    by_node = {n.node: n for n in s.nodes}
    assert [n.node for n in s.nodes] == ["route", "generate"]
    assert by_node["route"].count == 3
    assert by_node["route"].p50_ms == 200
    assert by_node["generate"].count == 2
    assert by_node["generate"].mean_ms == 1150


def test_chart_data_orders_oldest_first_and_zero_fills() -> None:
    newer = make_run(5, 50, [("route", 5), ("fetch_stats", 7)])
    older = make_run(4, 40, [("route", 4), ("generate", 30)])
    c = chart_data([newer, older])
    assert c.run_ids == ["r4", "r5"]
    assert c.questions == ["question 4", "question 5"]
    assert c.labels == ["12-23 09:04", "12-23 09:05"]
    assert [(d.node, d.data) for d in c.datasets] == [
        ("route", [4.0, 5.0]),
        ("generate", [30.0, 0.0]),
        ("fetch_stats", [0.0, 7.0]),
    ]
