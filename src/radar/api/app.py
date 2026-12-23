"""FastAPI application factory for the Research Radar web UI and API."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from radar.api.ingest import arxiv_ingest
from radar.api.reconnect import ReconnectingTools
from radar.api.routes_ask import router as ask_router
from radar.api.routes_data import router as data_router
from radar.api.routes_ingest import router as ingest_router
from radar.api.routes_pages import router as pages_router
from radar.api.state import IngestFn, RadarAppState, RuntimeFactory, ToolsFactory
from radar.api.templating import STATIC_DIR
from radar.config import Settings, get_settings
from radar.graph.runtime import open_runtime
from radar.kb.store import KnowledgeBase
from radar.mcp_client import open_radar_tools

logger = logging.getLogger(__name__)


def create_app(
    settings: Settings | None = None,
    *,
    runtime_factory: RuntimeFactory = open_runtime,
    tools_factory: ToolsFactory = open_radar_tools,
    ingest_fn: IngestFn = arxiv_ingest,
) -> FastAPI:
    """Build the app. One MCP session and one Runtime live for the app's lifetime.

    The Runtime and the routes share a :class:`ReconnectingTools` proxy, which reopens the
    MCP session once if it dies (e.g. the HTTP MCP server restarted) and retries the call.

    Tests inject fakes via the keyword arguments and drive the lifespan with
    `async with app.router.lifespan_context(app): ...` (ASGITransport does not run it).
    """
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        kb = KnowledgeBase(cfg.db_path)
        tools = ReconnectingTools(cfg, tools_factory)
        try:
            # RadarConnectionError from the MCP session propagates: the app fails to start.
            await tools.start()
            async with runtime_factory(cfg, tools=tools) as runtime:
                app.state.radar = RadarAppState(
                    settings=cfg, kb=kb, tools=tools, runtime=runtime, ingest_fn=ingest_fn
                )
                logger.info("Research Radar web app ready (model=%s)", cfg.model)
                yield
        except Exception:
            logger.exception("Research Radar failed to start; is the MCP server runnable?")
            raise
        finally:
            await tools.aclose()
            kb.close()

    app = FastAPI(title="Research Radar", version="0.1.0", lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    app.include_router(data_router)
    app.include_router(ask_router)
    app.include_router(ingest_router)
    app.include_router(pages_router)
    return app
