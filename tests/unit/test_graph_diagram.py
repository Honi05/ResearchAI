from __future__ import annotations

import re

import pytest

from radar.graph.diagram import graph_mermaid

# Node names from spec §8 (Nodes & edges). If Plan 04 named a node differently,
# that is a contract drift to fix in Plan 04's build.py, not here.
SPEC_NODES = [
    "route",
    "plan_query",
    "retrieve",
    "grade_docs",
    "rewrite",
    "generate",
    "check_citations",
    "record_run",
    "refuse",
    "fetch_stats",
    "fetch_paper",
]


@pytest.fixture(scope="module")
def mermaid() -> str:
    return graph_mermaid()


def test_mermaid_is_a_flowchart_with_start_and_end(mermaid: str) -> None:
    assert "graph TD" in mermaid
    assert "__start__" in mermaid
    assert "__end__" in mermaid


@pytest.mark.parametrize("node", SPEC_NODES)
def test_mermaid_contains_every_spec_node(mermaid: str, node: str) -> None:
    assert node in mermaid


def test_mermaid_is_deterministic() -> None:
    assert graph_mermaid() == graph_mermaid()


def _edges(mermaid: str) -> set[tuple[str, str]]:
    found: set[tuple[str, str]] = set()
    for line in mermaid.splitlines():
        match = re.match(r"\s*(\w+) (?:-->|-\.->|-\. .*? \.->) (\w+);", line)
        if match:
            found.add((match.group(1), match.group(2)))
    return found


@pytest.mark.parametrize(
    ("src", "dst"),
    [
        ("__start__", "route"),
        ("route", "refuse"),
        ("route", "fetch_stats"),
        ("route", "fetch_paper"),
        ("route", "plan_query"),
        ("plan_query", "retrieve"),
        ("retrieve", "grade_docs"),
        ("grade_docs", "generate"),
        ("grade_docs", "rewrite"),
        ("rewrite", "retrieve"),
        ("fetch_stats", "generate"),
        ("fetch_paper", "generate"),
        ("generate", "check_citations"),
        ("check_citations", "record_run"),
        ("refuse", "record_run"),
        ("record_run", "__end__"),
    ],
)
def test_mermaid_contains_key_edges(mermaid: str, src: str, dst: str) -> None:
    assert (src, dst) in _edges(mermaid)
