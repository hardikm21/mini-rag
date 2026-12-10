"""Pinecone (serverless) access: index setup, idempotent upsert, similarity search."""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from pinecone import Pinecone, ServerlessSpec

from . import config
from .errors import ServiceError

log = logging.getLogger(__name__)
_pc: Pinecone | None = None
_index = None


@dataclass
class Match:
    """One search hit, in the shape main.py expects."""
    id: str
    score: float
    vector: list[float]
    payload: dict


def _client() -> Pinecone:
    global _pc
    if _pc is None:
        if not config.PINECONE_API_KEY:
            raise ServiceError("Pinecone", "PINECONE_API_KEY is not set", 500)
        _pc = Pinecone(api_key=config.PINECONE_API_KEY)
    return _pc


def index():
    """Return the index, creating it on first use; fail loudly if the dimension does not match."""
    global _index
    if _index is not None:
        return _index
    try:
        pc = _client()
        name = config.PINECONE_INDEX
        if not pc.has_index(name):
            log.info("creating Pinecone index %s (dim=%d, cosine, %s/%s)",
                     name, config.EMBED_DIM, config.PINECONE_CLOUD, config.PINECONE_REGION)
            pc.create_index(
                name=name,
                dimension=config.EMBED_DIM,
                metric="cosine",
                spec=ServerlessSpec(cloud=config.PINECONE_CLOUD, region=config.PINECONE_REGION),
            )  # blocks until the index is ready
        else:
            desc = pc.describe_index(name)
            if desc.dimension != config.EMBED_DIM:
                raise ServiceError(
                    "Pinecone",
                    f"index '{name}' has dim {desc.dimension} but EMBED_DIM={config.EMBED_DIM}; "
                    "use a new index name or re-index",
                    500,
                )
        _index = pc.Index(name)
    except ServiceError:
        raise
    except Exception as exc:
        raise ServiceError("Pinecone", str(exc)) from exc
    return _index


def point_id(doc_id: str, chunk_index: int) -> str:
    """Deterministic ID with a doc prefix: re-ingesting overwrites, and all chunks of a doc can be listed by prefix."""
    return f"{doc_id}#{chunk_index:05d}"


def upsert_document(doc_id: str, payloads: list[dict], vectors: np.ndarray) -> None:
    idx = index()
    ns = config.PINECONE_NAMESPACE
    try:
        # Remove old chunks of this doc first (chunk count may differ if settings changed).
        # list() yields pages of IDs (ListItem objects with .id in SDK v10+, plain strings in older versions)
        old_ids = [getattr(item, "id", item) for page in idx.list(prefix=f"{doc_id}#", namespace=ns) for item in page]
        for i in range(0, len(old_ids), 1000):
            idx.delete(ids=old_ids[i : i + 1000], namespace=ns)

        records = [
            {"id": point_id(doc_id, p["position"]), "values": v.tolist(), "metadata": p}
            for p, v in zip(payloads, vectors)
        ]
        for i in range(0, len(records), 100):
            idx.upsert(vectors=records[i : i + 100], namespace=ns, show_progress=False)
    except Exception as exc:
        raise ServiceError("Pinecone", str(exc)) from exc


def search(query_vector: np.ndarray, limit: int, doc_ids: list[str] | None = None) -> list[Match]:
    """Return top-`limit` matches with metadata and vectors (vectors are needed for MMR)."""
    idx = index()
    try:
        res = idx.query(
            vector=query_vector.tolist(),
            top_k=limit,
            namespace=config.PINECONE_NAMESPACE,
            filter={"doc_id": {"$in": doc_ids}} if doc_ids else None,
            include_values=True,
            include_metadata=True,
        )
    except Exception as exc:
        raise ServiceError("Pinecone", str(exc)) from exc
    return [
        Match(id=m.id, score=float(m.score), vector=list(m.values), payload=dict(m.metadata or {}))
        for m in res.matches
    ]
