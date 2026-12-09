"""
FastAPI Application Entrypoint (`backend.app.main:app`).

Handles:
  - Lifespan startup/shutdown (SQLite migrations, FAISS load, trained NLP models, XiaoZhi MCP bridge)
  - X-Request-ID correlation & security headers middleware
  - Structured ErrorResponse exception handlers without leaking credentials or raw tracebacks
  - Unified serving of the single-page frontend dashboard
"""

from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.app.api.v1.endpoints.health import health_live, health_ready
from backend.app.api.v1.router import api_router
from backend.app.config import settings
from backend.app.db.engine import get_engine
from backend.app.db.migrations import run_migrations
from backend.app.nlp.sequence_models import intent_classifier_service
from backend.app.rag.retriever import hybrid_retriever
from backend.app.rag.vector_store import faiss_store
from backend.app.schemas.common import ErrorResponse
from backend.app.services.xiaozhi_mcp_service import xiaozhi_cloud_bridge

logging.basicConfig(
    level=getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("health_monitor.server")


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting %s v%s ...", settings.APP_NAME, settings.APP_VERSION)
    engine = get_engine()
    run_migrations(engine)

    if not faiss_store.load_from_disk():
        logger.info("FAISS index file not found on disk; building from SQLite chunks if present.")
        faiss_store.rebuild_from_sqlite()

    bm25_count = hybrid_retriever.refresh_bm25()
    ckpt_status = intent_classifier_service.load_checkpoints()
    logger.info(
        "Subsystems ready: FAISS=%d vectors, BM25=%d chunks, Models=%s",
        faiss_store.total_vectors,
        bm25_count,
        ckpt_status,
    )

    if settings.VISION_ENABLED:
        try:
            from backend.app.vision.repository import vision_repository

            vision_repository.purge_expired()
        except Exception as exc:
            logger.warning("Vision subsystem lazy startup check warning: %s", exc)

    xiaozhi_cloud_bridge.start()
    try:
        yield
    finally:
        await xiaozhi_cloud_bridge.stop()
        logger.info("Shutdown complete.")


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def request_tracing_and_security_headers(request: Request, call_next):
    req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
    request.state.request_id = req_id
    t0 = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)

    if request.url.path.startswith("/static"):
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
    else:
        logger.info(
            "%s %s -> %d (%.1fms) [%s]",
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
            req_id,
        )

    response.headers["X-Request-ID"] = req_id
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    return response


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    req_id = getattr(request.state, "request_id", None)
    logger.error("Unhandled exception [%s]: %s", req_id, exc, exc_info=True)
    body = ErrorResponse(
        error_code="INTERNAL_SERVER_ERROR",
        message="An unexpected server error occurred while processing the request.",
        recovery_hint="Check system diagnostics or retry the request.",
        request_id=req_id,
    )
    return JSONResponse(status_code=500, content=body.model_dump())


# API v1 routes
app.include_router(api_router, prefix=settings.API_V1_PREFIX)

# Root-level convenience aliases matching Crop Rover convention
app.add_api_route("/health/live", health_live, methods=["GET"], tags=["Health & Diagnostics"])
app.add_api_route("/health/ready", health_ready, methods=["GET"], tags=["Health & Diagnostics"])

# Static Frontend Serving
frontend_dir = settings.frontend_dir
if frontend_dir.exists():
    app.mount("/static", StaticFiles(directory=str(frontend_dir)), name="static")


@app.get("/", include_in_schema=False)
async def root_entry(request: Request) -> Any:
    accept = request.headers.get("accept", "")
    index_path = frontend_dir / "index.html"
    if "text/html" in accept and index_path.exists():
        return FileResponse(
            str(index_path),
            headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
        )
    return {
        "name": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "docs": "/docs",
        "api_prefix": settings.API_V1_PREFIX,
    }


@app.get("/style.css", include_in_schema=False)
async def serve_style_css():
    return FileResponse(
        str(frontend_dir / "style.css"),
        media_type="text/css",
        headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
    )


@app.get("/app.js", include_in_schema=False)
async def serve_app_js():
    return FileResponse(
        str(frontend_dir / "app.js"),
        media_type="application/javascript",
        headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
    )
