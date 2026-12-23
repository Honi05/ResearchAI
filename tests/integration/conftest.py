"""Fixtures for MCP integration tests (plan 03)."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
from mcp import ClientSession
from mcp.shared.memory import create_connected_server_and_client_session

from radar.kb.store import KnowledgeBase
from radar.mcp_server.server import build_server
from radar.models import Paper


def _paper(pid: str, title: str, abstract: str, categories: list[str], day: str) -> Paper:
    published = datetime.fromisoformat(f"{day}T12:00:00+00:00")
    return Paper(
        id=pid,
        title=title,
        abstract=abstract,
        authors=["Ada Lovelace", "Alan Turing"],
        categories=categories,
        published=published,
        updated=published,
        pdf_url=f"https://arxiv.org/pdf/{pid}",
    )


MCP_PAPERS: list[Paper] = [
    _paper(
        "2401.00001",
        "Transformer Attention Scaling Laws",
        "We study how transformer attention heads scale with model size and data.",
        ["cs.CL", "cs.AI"],
        "2024-01-10",
    ),
    _paper(
        "2402.00002",
        "Retrieval Augmented Generation for Question Answering",
        "Retrieval augmented generation grounds answers in retrieved passages.",
        ["cs.CL"],
        "2024-02-15",
    ),
    _paper(
        "2403.00003",
        "Reinforcement Learning for Robot Control",
        "Policy gradient reinforcement learning controls a robot arm.",
        ["cs.RO", "cs.AI"],
        "2024-03-20",
    ),
    _paper(
        "cs/0101001",
        "Classic Perceptron Networks",
        "An old-style identifier paper about perceptron networks.",
        ["cs.NE"],
        "2001-01-05",
    ),
]

ConnectFn = Callable[..., AbstractAsyncContextManager[ClientSession]]


@pytest.fixture
def mcp_db_path(tmp_path: Path) -> Path:
    return tmp_path / "mcp.db"


@pytest.fixture
def mcp_kb(mcp_db_path: Path) -> Iterator[KnowledgeBase]:
    kb = KnowledgeBase(mcp_db_path)
    kb.upsert_papers(MCP_PAPERS)
    yield kb
    kb.close()


@pytest.fixture
def connect() -> ConnectFn:
    """`async with connect(kb, allow_write=..., ingest_service=...) as session:` (in-memory).

    Deliberately a factory and not an async-generator fixture: the SDK's anyio task group
    must be entered and exited in the same task as the test body.
    """

    @asynccontextmanager
    async def _connect(kb: KnowledgeBase, **kwargs: Any) -> AsyncIterator[ClientSession]:
        server = build_server(kb, **kwargs)
        async with create_connected_server_and_client_session(server) as session:
            yield session

    return _connect
