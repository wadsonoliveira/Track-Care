"""Backward-compatible FastAPI entrypoint.

Run locally:
    uvicorn app:app --reload

The real implementation lives in src/trackcare/api.py
"""

from trackcare.api import app  # noqa: F401
