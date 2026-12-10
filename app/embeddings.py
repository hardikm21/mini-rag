"""Gemini embeddings over the REST API (no SDK, so fewer moving parts).

Free-tier aware: chunks are sent in batches that stay under a per-minute token
budget (EMBED_TPM_BUDGET), and if Gemini still answers 429 the call waits for the
delay Gemini asks for and retries.
"""
from __future__ import annotations

import logging
import re
import time

import httpx
import numpy as np

from . import config
from .chunker import count_tokens
from .errors import ServiceError

log = logging.getLogger(__name__)
_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:batchEmbedContents"
_RETRY_DELAY_RE = re.compile(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"')
MAX_RETRIES = 3
MAX_WAIT_S = 60


def _retry_after(resp: httpx.Response, attempt: int) -> float:
    """Seconds to wait before retrying: Gemini's retryDelay if given, else exponential backoff."""
    m = _RETRY_DELAY_RE.search(resp.text)
    if m:
        return min(float(m.group(1)) + 1, MAX_WAIT_S)
    return min(2.0 * 2**attempt, MAX_WAIT_S)


def _post_with_retry(url: str, payload: dict) -> dict:
    last_error = ""
    for attempt in range(MAX_RETRIES + 1):
        try:
            # Key goes in a header, not the URL, so it never shows up in logs.
            resp = httpx.post(url, headers={"x-goog-api-key": config.GEMINI_API_KEY}, json=payload, timeout=60)
        except httpx.HTTPError as exc:
            last_error = str(exc)
            wait = 2.0 * (attempt + 1)
        else:
            if resp.status_code == 200:
                return resp.json()
            last_error = f"HTTP {resp.status_code}: {resp.text[:300]}"
            if resp.status_code not in (429, 500, 502, 503, 504):
                break
            wait = _retry_after(resp, attempt)
        if attempt < MAX_RETRIES:
            log.warning("Gemini embeddings: %s, retrying in %.0fs", last_error[:80], wait)
            time.sleep(wait)
    if "429" in last_error[:10]:
        last_error = "free-tier rate limit reached (embedding tokens per minute). Wait a minute and try again."
    raise ServiceError("Gemini embeddings", last_error)


def _normalise(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vectors / norms


def _token_batches(texts: list[str]) -> list[list[int]]:
    """Group text indices so each batch stays under the token budget and the request-size cap."""
    budget = config.EMBED_TPM_BUDGET
    batches: list[list[int]] = []
    current: list[int] = []
    current_tokens = 0
    for i, text in enumerate(texts):
        n = count_tokens(text)
        if current and (current_tokens + n > budget or len(current) >= config.EMBED_BATCH):
            batches.append(current)
            current, current_tokens = [], 0
        current.append(i)
        current_tokens += n
    if current:
        batches.append(current)
    return batches


def embed(texts: list[str], task_type: str, title: str | None = None) -> np.ndarray:
    """Embed texts. task_type is RETRIEVAL_DOCUMENT for chunks, RETRIEVAL_QUERY for queries."""
    if not config.GEMINI_API_KEY:
        raise ServiceError("Gemini embeddings", "GEMINI_API_KEY is not set", 500)

    model = config.EMBED_MODEL
    url = _URL.format(model=model)
    out: list[list[float]] = [None] * len(texts)  # type: ignore[list-item]

    batches = _token_batches(texts)
    for b, idxs in enumerate(batches):
        if b > 0:
            # Each batch is close to a full minute of free-tier quota: wait for the window to reset.
            log.info("embedding batch %d/%d: pausing 60s for the per-minute token limit", b + 1, len(batches))
            time.sleep(60)
        requests = []
        for i in idxs:
            req = {
                "model": f"models/{model}",
                "content": {"parts": [{"text": texts[i]}]},
                "taskType": task_type,
                "outputDimensionality": config.EMBED_DIM,
            }
            if title and task_type == "RETRIEVAL_DOCUMENT":
                req["title"] = title
            requests.append(req)
        data = _post_with_retry(url, {"requests": requests})
        for i, e in zip(idxs, data["embeddings"]):
            out[i] = e["values"]

    vectors = np.asarray(out, dtype=np.float32)
    if vectors.shape[1] != config.EMBED_DIM:
        raise ServiceError(
            "Gemini embeddings",
            f"expected {config.EMBED_DIM} dims, got {vectors.shape[1]}",
        )
    # Truncated Matryoshka embeddings are not unit length, so normalise for cosine.
    return _normalise(vectors)
