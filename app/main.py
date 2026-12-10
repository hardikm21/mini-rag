"""Mini RAG: FastAPI app.

POST /api/ingest   paste text  -> chunk -> embed -> upsert to Pinecone
POST /api/upload   .txt/.md/.pdf file, same pipeline
POST /api/query    embed query -> Pinecone top-k -> MMR -> Cohere rerank -> Groq answer with [n] citations
GET  /api/health   provider status + active settings (no secrets)
"""
from __future__ import annotations

import hashlib
import io
import logging
import time
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import config, embeddings, llm, reranker, vectorstore
from .chunker import chunk_text, count_tokens
from .errors import ServiceError
from .mmr import mmr

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("mini-rag")

STATIC_DIR = Path(__file__).parent / "static"
NO_ANSWER_MESSAGE = "I couldn't find an answer to that in the provided text."

app = FastAPI(title="Mini RAG", version="1.0.0")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


# ---------- request / response models ----------
class IngestRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=config.MAX_TEXT_CHARS)
    title: str | None = Field(None, max_length=200)
    source: str | None = Field(None, max_length=300)


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    doc_ids: list[str] | None = Field(None, description="Restrict search to these documents")


# ---------- helpers ----------
def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)


def _cost(embed_tokens=0, llm_in=0, llm_out=0, rerank_calls=0) -> float:
    usd = (
        embed_tokens / 1e6 * config.PRICE_EMBED_PER_M
        + llm_in / 1e6 * config.PRICE_LLM_IN_PER_M
        + llm_out / 1e6 * config.PRICE_LLM_OUT_PER_M
        + rerank_calls / 1000 * config.PRICE_RERANK_PER_1K
    )
    return round(usd, 6)


def ingest_text(text: str, title: str | None, source: str | None) -> dict:
    t0 = time.perf_counter()
    timings: dict[str, float] = {}

    text = text.strip()
    if not text:
        raise HTTPException(400, "The text is empty.")
    doc_id = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
    title = (title or "").strip() or "Untitled document"
    source = (source or "").strip() or "pasted text"

    doc_tokens = count_tokens(text)
    if doc_tokens > config.MAX_DOC_TOKENS:
        raise HTTPException(
            413,
            f"Document is too large for the free-tier demo: about {doc_tokens:,} tokens "
            f"(limit {config.MAX_DOC_TOKENS:,}, roughly 20 pages). Split it into smaller parts.",
        )

    t = time.perf_counter()
    chunks = chunk_text(text, config.CHUNK_SIZE, config.CHUNK_OVERLAP)
    timings["chunk_ms"] = _ms(t)

    t = time.perf_counter()
    vectors = embeddings.embed([c.text for c in chunks], "RETRIEVAL_DOCUMENT", title=title)
    timings["embed_ms"] = _ms(t)

    payloads = [
        {
            "doc_id": doc_id,
            "title": title,
            "source": source,
            "section": c.section,
            "position": c.index,
            "token_start": c.token_start,
            "token_end": c.token_end,
            "char_start": c.char_start,
            "text": c.text,
        }
        for c in chunks
    ]
    t = time.perf_counter()
    vectorstore.upsert_document(doc_id, payloads, vectors)
    timings["upsert_ms"] = _ms(t)
    timings["total_ms"] = _ms(t0)

    embed_tokens = sum(count_tokens(c.text) for c in chunks)
    log.info("ingested doc %s (%s): %d chunks, %d tokens", doc_id, title, len(chunks), embed_tokens)
    return {
        "doc_id": doc_id,
        "title": title,
        "source": source,
        "chunks": len(chunks),
        "tokens": embed_tokens,
        "timings": timings,
        "est_cost_usd": _cost(embed_tokens=embed_tokens),
    }


# ---------- routes ----------
@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return FileResponse(STATIC_DIR / "favicon.svg", media_type="image/svg+xml")


@app.get("/api/health")
def health():
    missing = config.missing_keys()
    return {
        "status": "ok" if not missing else "missing_config",
        "missing_env": missing,
        "settings": config.public_settings(),
    }


@app.post("/api/ingest")
def ingest(req: IngestRequest):
    return ingest_text(req.text, req.title, req.source)


@app.post("/api/upload")
async def upload(file: UploadFile = File(...), title: str | None = Form(None)):
    name = file.filename or "upload"
    raw = await file.read(config.MAX_UPLOAD_BYTES + 1)
    if len(raw) > config.MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"File too large (max {config.MAX_UPLOAD_BYTES // 1_000_000} MB).")

    suffix = Path(name).suffix.lower()
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader

            reader = PdfReader(io.BytesIO(raw))
            text = "\n\n".join((page.extract_text() or "") for page in reader.pages)
        except Exception as exc:
            raise HTTPException(400, f"Could not read PDF: {exc}") from exc
    elif suffix in (".txt", ".md", ".markdown", ".csv", ""):
        text = raw.decode("utf-8", errors="replace")
    else:
        raise HTTPException(415, "Supported files: .txt, .md, .pdf")

    if not text.strip():
        raise HTTPException(400, "No extractable text found in the file (scanned PDFs are not supported).")
    return ingest_text(text, title or Path(name).stem, name)


@app.post("/api/query")
def query(req: QueryRequest):
    t0 = time.perf_counter()
    timings: dict[str, float] = {}
    q = req.query.strip()

    # 1. Embed the query
    t = time.perf_counter()
    qvec = embeddings.embed([q], "RETRIEVAL_QUERY")[0]
    timings["embed_ms"] = _ms(t)

    # 2. Vector search (top-k candidates)
    t = time.perf_counter()
    points = vectorstore.search(qvec, config.RETRIEVE_K, req.doc_ids or None)
    timings["retrieve_ms"] = _ms(t)

    base = {"query": q, "retrieved": len(points), "settings": config.public_settings()}
    if not points:
        timings["total_ms"] = _ms(t0)
        return {**base, "answer": NO_ANSWER_MESSAGE, "no_answer": True, "reason": "no_documents",
                "sources": [], "timings": timings, "usage": {}, "est_cost_usd": 0.0}

    # 3. MMR for diversity
    t = time.perf_counter()
    cand_vecs = np.asarray([p.vector for p in points], dtype=np.float32)
    keep = mmr(qvec, cand_vecs, config.MMR_K, config.MMR_LAMBDA)
    candidates = [points[i] for i in keep]
    timings["mmr_ms"] = _ms(t)

    # 4. Rerank with a cross-encoder
    t = time.perf_counter()
    ranked = reranker.rerank(q, [p.payload["text"] for p in candidates], config.RERANK_TOP_N)
    timings["rerank_ms"] = _ms(t)

    passages = []
    for idx, score in ranked:
        p = candidates[idx]
        passages.append({
            "title": p.payload.get("title", ""),
            "source": p.payload.get("source", ""),
            "section": p.payload.get("section", ""),
            "position": p.payload.get("position", 0),
            "doc_id": p.payload.get("doc_id", ""),
            "text": p.payload.get("text", ""),
            "vector_score": round(float(p.score), 4),
            "rerank_score": round(score, 4),
        })

    usage = {"query_tokens": count_tokens(q), "llm_prompt_tokens": 0, "llm_completion_tokens": 0}
    top_score = passages[0]["rerank_score"] if passages else 0.0

    # 5. Guard: weak evidence -> answer "not found" without calling the LLM
    if top_score < config.MIN_RERANK_SCORE:
        timings["total_ms"] = _ms(t0)
        return {**base, "answer": NO_ANSWER_MESSAGE, "no_answer": True, "reason": "low_relevance",
                "top_rerank_score": top_score, "sources": _sources(passages, []), "timings": timings,
                "usage": usage, "est_cost_usd": _cost(embed_tokens=usage["query_tokens"], rerank_calls=1)}

    # 6. Grounded answer
    t = time.perf_counter()
    result = llm.answer(q, passages)
    timings["llm_ms"] = _ms(t)
    timings["total_ms"] = _ms(t0)

    usage["llm_prompt_tokens"] = result["prompt_tokens"]
    usage["llm_completion_tokens"] = result["completion_tokens"]
    no_answer = result["no_answer"]
    log.info("query=%r top_rerank=%.3f cited=%s no_answer=%s total_ms=%s",
             q[:80], top_score, result["cited"], no_answer, timings["total_ms"])
    return {
        **base,
        "answer": NO_ANSWER_MESSAGE if no_answer else result["text"],
        "no_answer": no_answer,
        "reason": "model_declined" if no_answer else None,
        "top_rerank_score": top_score,
        "sources": _sources(passages, [] if no_answer else result["cited"]),
        "timings": timings,
        "usage": usage,
        "est_cost_usd": _cost(
            embed_tokens=usage["query_tokens"],
            llm_in=result["prompt_tokens"],
            llm_out=result["completion_tokens"],
            rerank_calls=1,
        ),
    }


def _sources(passages: list[dict], cited: list[int]) -> list[dict]:
    return [{"n": i, "cited": i in cited, **p} for i, p in enumerate(passages, start=1)]


# ---------- error handling ----------
@app.exception_handler(ServiceError)
async def service_error_handler(_: Request, exc: ServiceError):
    log.error("provider error: %s", exc)
    return JSONResponse(status_code=exc.status_code,
                        content={"detail": f"{exc.provider} error: {exc.message}"})


@app.exception_handler(RequestValidationError)
async def validation_error_handler(_: Request, exc: RequestValidationError):
    # Return short messages only (the default echoes the whole input back, which can be huge).
    msgs = []
    for e in exc.errors():
        field = ".".join(str(x) for x in e.get("loc", [])[1:]) or "request"
        msg = e.get("msg", "invalid value")
        if e.get("type") == "string_too_long" and field == "text":
            msg = f"Text is too long (max {config.MAX_TEXT_CHARS:,} characters, roughly 20 pages)."
        msgs.append(f"{field}: {msg}")
    return JSONResponse(status_code=422, content={"detail": "; ".join(msgs)})


@app.exception_handler(Exception)
async def unhandled_error_handler(_: Request, exc: Exception):
    log.exception("unhandled error")
    return JSONResponse(status_code=500, content={"detail": "Internal server error. Check the server logs."})
