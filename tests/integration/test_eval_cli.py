from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
import yaml
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from typer.testing import CliRunner

from radar.cli import app
from radar.evals import cli as eval_cli
from radar.evals.corpus import write_corpus
from radar.graph.react_baseline import ReactUnsupportedModelError
from radar.models import RunRecord
from radar.testing.fakes import sample_paper

runner = CliRunner()

PAPERS = [
    sample_paper(
        "2406.00001",
        "Retrieval augmented generation [RAG] survey",
        "We survey retrieval augmented generation.",
    ),
    sample_paper(
        "2406.00002", "Speculative decoding with tree drafts", "Tree drafts make decoding faster."
    ),
]
GOLDEN = [
    {
        "id": "q1",
        "question": "Which survey covers retrieval augmented generation?",
        "type": "single-fact",
        "expected_intent": "search",
        "expected_ids": ["2406.00001"],
        "key_points": ["RAG survey"],
    },
    {
        "id": "q2",
        "question": "What is the weather in Paris?",
        "type": "out-of-scope",
        "expected_intent": "out_of_scope",
    },
]


@pytest.fixture
def workspace(tmp_path: Path) -> dict[str, Path]:
    corpus = tmp_path / "eval" / "corpus.jsonl"
    write_corpus(PAPERS, corpus)
    golden = tmp_path / "eval" / "golden.yaml"
    golden.write_text(yaml.safe_dump(GOLDEN), encoding="utf-8")
    db = tmp_path / "data" / "eval.db"
    result = runner.invoke(app, ["eval", "build-db", "--corpus", str(corpus), "--db", str(db)])
    assert result.exit_code == 0, result.output
    assert "indexed 2 papers" in result.output
    return {
        "corpus": corpus,
        "golden": golden,
        "db": db,
        "reports": tmp_path / "reports",
        "root": tmp_path,
    }


def test_build_db_missing_corpus(tmp_path: Path) -> None:
    result = runner.invoke(
        app,
        [
            "eval",
            "build-db",
            "--corpus",
            str(tmp_path / "nope.jsonl"),
            "--db",
            str(tmp_path / "x.db"),
        ],
    )
    assert result.exit_code == 1 and "fetch-corpus" in result.output


def test_check_golden_ok_and_missing_ids(workspace: dict[str, Path]) -> None:
    ok = runner.invoke(
        app,
        [
            "eval",
            "check-golden",
            "--golden",
            str(workspace["golden"]),
            "--db",
            str(workspace["db"]),
            "--show-hits",
        ],
    )
    assert ok.exit_code == 0, ok.output
    assert "2 golden items OK" in ok.output
    assert re.search(r"\* [B-][F-] 2406\.00001", ok.output)
    assert "[RAG]" in ok.output  # rich markup in titles is escaped, not swallowed
    assert "warning:" in ok.output  # thin type coverage in this tiny set
    bad = [dict(GOLDEN[0], expected_ids=["2406.99999"])]
    workspace["golden"].write_text(yaml.safe_dump(bad), encoding="utf-8")
    result = runner.invoke(
        app,
        [
            "eval",
            "check-golden",
            "--golden",
            str(workspace["golden"]),
            "--db",
            str(workspace["db"]),
        ],
    )
    assert result.exit_code == 1 and "2406.99999" in result.output


def test_run_retrieval_only_then_threshold_and_compare(workspace: dict[str, Path]) -> None:
    result = runner.invoke(
        app,
        [
            "eval",
            "run",
            "--retrieval-only",
            "--golden",
            str(workspace["golden"]),
            "--db",
            str(workspace["db"]),
            "--reports-dir",
            str(workspace["reports"]),
        ],
    )
    assert result.exit_code == 0, result.output
    reports = sorted(workspace["reports"].glob("*.json"))
    assert len(reports) == 1 and reports[0].with_suffix(".md").exists()
    data = json.loads(reports[0].read_text(encoding="utf-8"))
    assert data["kind"] == "retrieval" and set(data["retrieval"]) == {"bm25", "fts5"}

    thresholds = workspace["root"] / "eval" / "thresholds.yaml"
    result = runner.invoke(
        app, ["eval", "set-threshold", str(reports[0]), "--out", str(thresholds)]
    )
    assert result.exit_code == 0, result.output
    assert "recall@5" in thresholds.read_text(encoding="utf-8")

    out = workspace["root"] / "cmp.md"
    result = runner.invoke(app, ["eval", "compare", str(reports[0]), "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert "(bm25)" in out.read_text(encoding="utf-8")


def test_run_requires_built_db(tmp_path: Path, workspace: dict[str, Path]) -> None:
    result = runner.invoke(
        app,
        [
            "eval",
            "run",
            "--retrieval-only",
            "--golden",
            str(workspace["golden"]),
            "--db",
            str(tmp_path / "missing.db"),
        ],
    )
    assert result.exit_code == 1 and "build-db" in result.output


def test_run_rejects_unknown_variant(workspace: dict[str, Path]) -> None:
    result = runner.invoke(
        app, ["eval", "run", "--variant", "agentic", "--golden", str(workspace["golden"])]
    )
    assert result.exit_code == 2 and "graph or react" in result.output


class _Runtime:
    async def ask(self, question: str, thread_id: str | None = None) -> RunRecord:
        cited = ["2406.00001"] if "survey" in question else []
        return RunRecord(
            run_id=f"r-{thread_id}",
            thread_id=thread_id or "t",
            variant="graph",
            question=question,
            answer="A survey [2406.00001]." if cited else "That is out of scope.",
            intent="search" if cited else "out_of_scope",
            retrieved_ids=cited,
            citations=cited,
            model="fake:answer",
            created_at=datetime(2024, 6, 1, tzinfo=UTC),
            total_ms=120.0,
            tokens_in=100,
            tokens_out=20,
        )


def test_full_run_with_fake_runtime_and_judge(
    workspace: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Any] = {}

    @asynccontextmanager
    async def fake_open_runtime(
        settings: Any, *, variant: str = "graph", **_: Any
    ) -> AsyncIterator[_Runtime]:
        seen["settings"], seen["variant"] = settings, variant
        yield _Runtime()

    def fake_model(spec: str) -> GenericFakeChatModel:
        seen.setdefault("specs", []).append(spec)
        return GenericFakeChatModel(
            messages=iter(
                [
                    AIMessage(
                        content='{"correctness": 1.0, "faithfulness": 0.75, "rationale": "fine"}'
                    )
                ]
            )
        )

    monkeypatch.setattr(eval_cli, "open_runtime", fake_open_runtime)
    monkeypatch.setattr(eval_cli, "get_chat_model", fake_model)
    prices = workspace["root"] / "prices.yaml"
    prices.write_text("fake:*: {input: 1.0, output: 2.0}\n", encoding="utf-8")
    result = runner.invoke(
        app,
        [
            "eval",
            "run",
            "--variant",
            "graph",
            "--model",
            "fake:answer",
            "--judge-model",
            "fake:judge",
            "--golden",
            str(workspace["golden"]),
            "--db",
            str(workspace["db"]),
            "--reports-dir",
            str(workspace["reports"]),
            "--prices",
            str(prices),
        ],
    )
    assert result.exit_code == 0, result.output
    assert seen["variant"] == "graph" and seen["specs"] == ["fake:judge"]
    assert seen["settings"].model == "fake:answer" and seen["settings"].db_path == workspace["db"]
    data = json.loads(next(workspace["reports"].glob("*.json")).read_text(encoding="utf-8"))
    assert data["kind"] == "full"
    assert data["metrics"]["correctness"] == 1.0 and data["metrics"]["faithfulness"] == 0.75
    assert data["metrics"]["refusal_correctness"] == 1.0
    answer_cost = next(c for c in data["costs"] if c["role"] == "answer")
    assert answer_cost["tokens_in"] == 200 and answer_cost["cost_usd"] == pytest.approx(0.00028)


def test_full_run_react_with_claude_code_fails_cleanly(
    workspace: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    @asynccontextmanager
    async def refusing(settings: Any, **_: Any) -> AsyncIterator[Any]:
        raise ReactUnsupportedModelError("needs native tool calling; claude-code has none")
        yield  # pragma: no cover

    monkeypatch.setattr(eval_cli, "open_runtime", refusing)
    result = runner.invoke(
        app,
        [
            "eval",
            "run",
            "--variant",
            "react",
            "--model",
            "claude-code:sonnet",
            "--no-judge",
            "--golden",
            str(workspace["golden"]),
            "--db",
            str(workspace["db"]),
        ],
    )
    assert result.exit_code == 2
    assert "claude-code" in result.output
