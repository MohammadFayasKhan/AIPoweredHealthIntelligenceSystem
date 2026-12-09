"""
Central v1 router aggregator.
"""

from fastapi import APIRouter

from backend.app.api.v1.endpoints import (
    admin,
    alerts,
    chat,
    documents,
    health,
    iot,
    nlp_lab,
    voice,
    xiaozhi,
)
from backend.app.vision.router import router as vision_router

api_router = APIRouter()
api_router.include_router(health.router, tags=["Health & Diagnostics"])
api_router.include_router(iot.router, prefix="/iot", tags=["IoT Telemetry & WebSockets"])
api_router.include_router(alerts.router, prefix="/alerts", tags=["Alerts & Thresholds"])
api_router.include_router(documents.router, prefix="/documents", tags=["Medical Documents & RAG"])
api_router.include_router(chat.router, prefix="/chat", tags=["Grounded RAG Chatbot"])
api_router.include_router(voice.router, prefix="/voice", tags=["Groq Speech Pipeline"])
api_router.include_router(nlp_lab.router, prefix="/nlp", tags=["NLP & Retrieval Lab"])
api_router.include_router(xiaozhi.router, prefix="/xiaozhi", tags=["XiaoZhi AI Assistant"])
api_router.include_router(vision_router, prefix="/vision", tags=["Health Vision & Wellness Agents"])
api_router.include_router(admin.router, tags=["Settings & Database Admin"])
