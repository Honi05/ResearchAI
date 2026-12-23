"""Optional LangSmith tracing (env-toggled) and the per-run RunnableConfig."""

from __future__ import annotations

import contextlib
import os
from collections.abc import Sequence
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.runnables import RunnableConfig

_TRUTHY = {"1", "true", "yes", "on"}


def langsmith_enabled() -> bool:
    """True when LangSmith tracing is switched on *and* an API key is present.

    LangChain itself reads ``LANGSMITH_TRACING`` / ``LANGSMITH_API_KEY`` and traces
    automatically; this helper only reports the state (CLI banner, README demo).
    """
    flag = os.environ.get("LANGSMITH_TRACING") or os.environ.get("LANGCHAIN_TRACING_V2") or ""
    key = os.environ.get("LANGSMITH_API_KEY") or os.environ.get("LANGCHAIN_API_KEY")
    return flag.strip().lower() in _TRUTHY and bool(key)


def run_config(
    *,
    variant: str,
    model: str,
    thread_id: str,
    run_id: str,
    callbacks: Sequence[BaseCallbackHandler],
) -> RunnableConfig:
    """Build the RunnableConfig for one graph/agent run.

    Tags and metadata make LangSmith traces filterable by variant and model; when
    ``run_id`` is a UUID it becomes the root trace id, so radar run ids match traces.
    """
    config = RunnableConfig(
        configurable={"thread_id": thread_id},
        callbacks=list(callbacks),
        tags=["radar", f"variant:{variant}", f"model:{model}"],
        metadata={
            "radar_variant": variant,
            "radar_model": model,
            "radar_thread_id": thread_id,
            "radar_run_id": run_id,
        },
        run_name=f"radar-{variant}",
        recursion_limit=50,
    )
    with contextlib.suppress(ValueError):
        config["run_id"] = UUID(run_id)
    return config
