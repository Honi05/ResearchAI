"""Optional LangSmith integration: golden dataset sync and an aevaluate() experiment."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from radar.evals.golden import GoldenItem
from radar.evals.metrics import RECALL_AT_5, recall_at_k
from radar.evals.runner import AskRuntime

DEFAULT_DATASET = "research-radar-golden"


def golden_examples(items: Sequence[GoldenItem]) -> list[dict[str, Any]]:
    return [
        {
            "inputs": {"question": item.question},
            "outputs": {
                "expected_ids": item.expected_ids,
                "key_points": item.key_points,
                "expected_intent": item.expected_intent,
                "should_refuse": item.should_refuse,
            },
            "metadata": {"question_id": item.id, "type": item.type},
        }
        for item in items
    ]


def sync_golden_dataset(
    items: Sequence[GoldenItem], *, dataset_name: str = DEFAULT_DATASET, client: Any = None
) -> int:
    """Create the dataset if needed and add examples whose question_id is not there yet.
    Returns the number of examples added. Never deletes or edits existing examples."""
    if client is None:
        from langsmith import Client

        client = Client()
    if not client.has_dataset(dataset_name=dataset_name):
        client.create_dataset(dataset_name, description="Research Radar golden questions")
    existing = {
        (ex.metadata or {}).get("question_id")
        for ex in client.list_examples(dataset_name=dataset_name)
    }
    new = [ex for ex in golden_examples(items) if ex["metadata"]["question_id"] not in existing]
    if new:
        client.create_examples(dataset_name=dataset_name, examples=new)
    return len(new)


def recall_evaluator(outputs: dict[str, Any], reference_outputs: dict[str, Any]) -> dict[str, Any]:
    expected = reference_outputs.get("expected_ids") or []
    if not expected:
        return {"key": RECALL_AT_5, "score": None}
    return {"key": RECALL_AT_5, "score": recall_at_k(outputs.get("retrieved_ids", []), expected)}


async def run_langsmith_experiment(
    runtime: AskRuntime, *, dataset_name: str = DEFAULT_DATASET, experiment_prefix: str
) -> Any:
    from langsmith import aevaluate

    async def target(inputs: dict[str, Any]) -> dict[str, Any]:
        run = await runtime.ask(inputs["question"])
        return {
            "answer": run.answer,
            "retrieved_ids": run.retrieved_ids,
            "citations": run.citations,
        }

    return await aevaluate(
        target,
        data=dataset_name,
        evaluators=[recall_evaluator],
        experiment_prefix=experiment_prefix,
        max_concurrency=1,
    )
