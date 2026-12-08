"""
Root ASGI entrypoint (`uvicorn app:app`).
"""

from backend.app.main import app

__all__ = ["app"]
