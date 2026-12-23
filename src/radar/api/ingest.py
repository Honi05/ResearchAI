"""Default ingest function used by POST /api/ingest (real arXiv over HTTP)."""

from __future__ import annotations

from radar.api.schemas import IngestRequest
from radar.ingest.arxiv_client import ArxivClient
from radar.ingest.service import IngestService
from radar.kb.store import KnowledgeBase
from radar.models import IngestResult


async def arxiv_ingest(kb: KnowledgeBase, req: IngestRequest) -> IngestResult:
    async with ArxivClient() as client:
        return await IngestService(kb, client).ingest(
            category=req.category, query=req.query, max_results=req.max_results
        )
