"""Entry point for Vercel (it looks for a top-level `app` in main.py).

Locally you can keep using:  uvicorn app.main:app --reload
"""
from app.main import app  # noqa: F401
