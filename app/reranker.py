"""Cohere Rerank (cross-encoder) over the REST API."""
from __future__ import annotations

import logging

import httpx

from . import config
from .errors import ServiceError

log = logging.getLogger(__name__)
_URL = "https://api.cohere.com/v2/rerank"


def rerank(query: str, documents: list[str], top_n: int) -> list[tuple[int, float]]:
    """Return [(index_into_documents, relevance_score)] sorted best-first."""
    if not documents:
        return []
    if not config.COHERE_API_KEY:
        raise ServiceError("Cohere rerank", "COHERE_API_KEY is not set", 500)
    try:
        resp = httpx.post(
            _URL,
            headers={"Authorization": f"Bearer {config.COHERE_API_KEY}"},
            json={
                "model": config.RERANK_MODEL,
                "query": query,
                "documents": documents,
                "top_n": min(top_n, len(documents)),
            },
            timeout=30,
        )
    except httpx.HTTPError as exc:
        raise ServiceError("Cohere rerank", str(exc)) from exc
    if resp.status_code != 200:
        raise ServiceError("Cohere rerank", f"HTTP {resp.status_code}: {resp.text[:300]}")
    results = resp.json()["results"]
    return [(r["index"], float(r["relevance_score"])) for r in results]
