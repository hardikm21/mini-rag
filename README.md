# Mini RAG

A small retrieval-augmented question-answering app. Paste text or upload a file, ask a question, and get an answer grounded in your text with inline citations like `[1]` that link to the source passages.

- **Live demo:** https://mini-rag-pied.vercel.app/
- **Resume:** https://drive.google.com/file/d/1lSAniSwbO555pHxPPDclW7TZ_nr9Wx1r/view?usp=sharing
- **Author:** Hardik Mittal · **GitHub:** https://github.com/hardikm21/mini-rag

**Pipeline:** text → token chunking → Gemini embeddings → **Pinecone (serverless)** → top-20 vector search → **MMR** (8) → **Cohere Rerank** (top 4) → **Groq gpt-oss-120b** answer with `[n]` citations.

---

## Architecture

```mermaid
flowchart LR
    subgraph Browser
        UI[index.html + app.js<br/>paste / upload · query · answer + sources]
    end
    subgraph Server["FastAPI (Vercel Function)"]
        ING["/api/ingest · /api/upload"]
        QRY["/api/query"]
        CH[chunker<br/>1000 tok, 120 overlap]
        MMR[MMR<br/>λ = 0.6]
        GUARD{top rerank<br/>score ≥ 0.10?}
    end
    EMB[(Gemini<br/>gemini-embedding-001<br/>768-d)]
    VDB[(Pinecone serverless<br/>mini-rag-chunks<br/>768-d · cosine)]
    RR[(Cohere<br/>rerank-v3.5)]
    LLM[(Groq<br/>gpt-oss-120b)]

    UI -->|text / file| ING --> CH --> EMB --> VDB
    UI -->|question| QRY --> EMB
    QRY -->|top-20 + vectors| VDB
    VDB --> MMR -->|8 diverse chunks| RR --> GUARD
    GUARD -->|yes: 4 passages| LLM -->|answer + citations| UI
    GUARD -->|no| UI
```

**Query flow, step by step**

1. Embed the question with `taskType=RETRIEVAL_QUERY`.
2. Pull the 20 nearest chunks from Pinecone (optionally filtered to the documents added in this browser session).
3. Run **MMR** on those 20 to keep 8 that are relevant but not near-duplicates (the overlap between chunks makes duplicates common).
4. **Rerank** the 8 with Cohere's cross-encoder and keep the top 4.
5. If the best rerank score is below `0.10`, return "not found" **without calling the LLM** (saves cost, prevents made-up answers).
6. Otherwise, send the 4 numbered passages to the LLM with a strict grounding prompt. The model must cite `[n]` for every fact or reply `NO_ANSWER`. Citation numbers that don't match a passage are removed.
7. The UI shows the answer, clickable citations, all 4 source passages (cited ones highlighted, with rerank and vector scores), per-stage timings, token counts and an estimated cost.

---

## Vector index configuration

| Setting | Value |
|---|---|
| Provider | Pinecone, serverless index on the free Starter plan |
| Index name | `mini-rag-chunks` (env `PINECONE_INDEX`) |
| Cloud / region | AWS `us-east-1` |
| Namespace | `default` (env `PINECONE_NAMESPACE`) |
| Dimensionality | **768** (`gemini-embedding-001` with `outputDimensionality=768`, re-normalised to unit length) |
| Metric | Cosine |
| Vector ID | `{doc_id}#{chunk_index:05d}`, deterministic and prefix-listable |
| `doc_id` | first 16 hex chars of SHA-256 of the document text |

**Metadata per vector** (filterable automatically, no schema needed): `doc_id`, `title`, `source` (file name or "pasted text"), `section` (nearest heading above the chunk), `position` (chunk index), `token_start`, `token_end`, `char_start`, `text`.

**Index creation:** the app creates the index on first use (`dimension=768`, `metric=cosine`, `ServerlessSpec(aws, us-east-1)`), so there is no manual console setup. If an index with that name already exists with a different dimension, the app stops with a clear error instead of writing bad vectors. Vectors are supplied by the app (bring-your-own embeddings), not by Pinecone's hosted embedding models, so the embedding model can be changed independently of the database.

**Upsert strategy:** on ingest, the app lists all existing IDs with the prefix `{doc_id}#` and deletes them, then upserts the new chunks in batches of 100. Because IDs are deterministic and the `doc_id` is a content hash, re-uploading the same text replaces it instead of creating duplicates, and changing chunk settings never leaves stale chunks behind. Queries filter with `{"doc_id": {"$in": [...]}}` to search only the current session's documents.

## Chunking

| Parameter | Value |
|---|---|
| Tokenizer | `tiktoken` `cl100k_base` (falls back to whitespace tokens if unavailable) |
| Chunk size | **1000 tokens** (`CHUNK_SIZE`) |
| Overlap | **120 tokens, 12%** (`CHUNK_OVERLAP`) |
| Method | Sliding token window, stride = size − overlap |
| Section detection | Markdown headings, or short standalone lines between blank lines |

1000 tokens keeps a full idea together while leaving room for 4 passages in the LLM prompt. The 12% overlap means a sentence cut at a boundary still appears whole in the neighbouring chunk.

## Retriever and reranker settings

| Stage | Setting |
|---|---|
| Vector search | top-k = **20** (`RETRIEVE_K`), returns vectors for MMR |
| MMR | keep **8** (`MMR_K`), λ = **0.6** (`MMR_LAMBDA`); computed in `app/mmr.py` |
| Reranker | Cohere `rerank-v3.5`, top-n = **4** (`RERANK_TOP_N`) |
| Max document size | **30,000 tokens** (`MAX_DOC_TOKENS`, ~20 pages), see Remarks |
| No-answer threshold | top rerank score < **0.10** (`MIN_RERANK_SCORE`) → skip the LLM |
| LLM | Groq `openai/gpt-oss-120b`, temperature 0.1, `reasoning_effort=low`, max 2000 completion tokens (reasoning counts toward this) |

**Why both MMR and a reranker:** the vector search is a bi-encoder (query and chunk embedded separately: fast but approximate). The reranker is a cross-encoder that reads query and passage together: more accurate but too slow to run on everything. MMR first removes near-duplicate candidates so the reranker's 4 slots aren't wasted on overlapping chunks.

## Providers

| Role | Provider | Why |
|---|---|---|
| Embeddings | Google AI Studio, `gemini-embedding-001` | Free tier, strong retrieval quality, adjustable dimension |
| Vector DB | Pinecone (serverless) | Fully managed, free Starter plan without a card, metadata filtering; named in the role's JD |
| Reranker | Cohere `rerank-v3.5` | Widely used cross-encoder with a free trial key |
| LLM | Groq, `openai/gpt-oss-120b` | Free tier, very low latency, Groq's recommended replacement for the retired Llama 3.3 70B |
| Hosting | Vercel (Python runtime) | Free, no card, deploys from GitHub, env-var secrets, no idle sleep; Dockerfile + `render.yaml` kept for Render as an alternative |

All provider calls run on the server; API keys never reach the browser.

---

## Quick start (local)

Requires Python 3.11+.

```bash
git clone https://github.com/hardikm21/mini-rag.git
cd mini-rag
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # Windows: copy .env.example .env
# fill in the 4 keys in .env
uvicorn app.main:app --reload
```

Open http://localhost:8000. `GET /api/health` shows whether any keys are missing. API docs are at `/docs`.

### Keys you need (all have free tiers)

| Variable | Where |
|---|---|
| `GEMINI_API_KEY` | https://aistudio.google.com/apikey |
| `PINECONE_API_KEY` | https://app.pinecone.io → API keys (the index is created automatically) |
| `COHERE_API_KEY` | https://dashboard.cohere.com/api-keys |
| `GROQ_API_KEY` | https://console.groq.com/keys |

## Deploy

**Vercel (used for the live demo):** import the GitHub repo at https://vercel.com/new. Vercel detects FastAPI through the root `main.py` (which re-exports `app.main:app`) and installs `requirements.txt`. Add the 4 keys under *Environment Variables* and deploy. The app runs as a single Vercel Function, so there is no idle sleep like on other free hosts.

**Render (alternative):** push to GitHub → Render dashboard → *New → Blueprint* → select the repo (it reads `render.yaml`) → paste the 4 keys when prompted → deploy. Health check: `/api/health`.

**Hugging Face Spaces (alternative):** create a *Docker* Space, push this repo, add the 4 keys under *Settings → Secrets*, and add a variable `PORT=7860`. Spaces also needs this block at the very top of the Space's README:

```yaml
---
title: Mini RAG
sdk: docker
app_port: 7860
---
```

## API

| Method | Path | Body |
|---|---|---|
| POST | `/api/ingest` | `{"text": "...", "title": "optional", "source": "optional"}` |
| POST | `/api/upload` | multipart `file` (.txt, .md, .pdf ≤ 2 MB), optional `title` |
| POST | `/api/query` | `{"query": "...", "doc_ids": ["optional", "filter"]}` |
| GET | `/api/health` | – |

---

## Evaluation

`eval/` contains a gold set and a script that runs against any deployed URL:

```bash
python eval/run_eval.py                         # local
python eval/run_eval.py https://<your-app>.onrender.com
```

- `eval/sample_doc.md`: a fictional library handbook written for this test (so every answer has one known source).
- `eval/gold_set.json`: **5 Q/A pairs** plus 1 out-of-scope question that should return "not found".
- The script reports, per question: **retrieval hit** (did the evidence sentence reach the LLM, i.e. recall@4), **answer correct** (all expected facts present), and **citation ok** (a cited passage contains the evidence). It writes `eval/results.md`.

Checking retrieval separately from the answer shows whether a failure came from search or from generation.

**Results** (run against the live Vercel deployment, 10 Dec 2026; full output in `eval/results.md`):

Server: `https://mini-rag-pied.vercel.app` · document chunks: 2

| # | Question | Retrieval hit | Answer correct | Citation ok | Top rerank | Latency |
|---|---|---|---|---|---|---|
| 1 | How many items can a standard member borrow at once, and for how long are books loaned? | ✅ | ✅ | ✅ | 0.821 | 1178 ms |
| 2 | What is the late fee for a board game and is there a maximum? | ✅ | ✅ | ✅ | 0.738 | 1048 ms |
| 3 | When does the library open on Sundays? | ✅ | ✅ | ✅ | 0.607 | 1133 ms |
| 4 | Who is allowed to use the laser cutter? | ✅ | ✅ | ✅ | 0.492 | 1811 ms |
| 5 | How much does it cost a business to book a meeting room, and how far ahead can rooms be booked? | ✅ | ✅ | ✅ | 0.660 | 1829 ms |
| 6 | What is the library's annual budget? | n/a | ✅ | n/a | 0.231 | 729 ms |

- **Retrieval recall@top-n:** 100% (evidence passage reached the LLM)
- **Citation accuracy:** 100% (a cited passage contains the evidence)
- **Answer success rate:** 100% (6/6, incl. 1 out-of-scope question)
- **Average latency:** 1288 ms

**Notes on precision/recall:** with top-4 passages per question, retrieval recall was 100%. Precision is lower by design: of the 4 passages sent to the LLM, usually only 1 holds the evidence, and the citation check confirms the model cited that one. For Q6 the top rerank score (0.231) passed the 0.10 threshold, so the LLM was called and declined via the grounding rule. Both no-answer layers (score threshold and prompt rule) are therefore exercised. Caveat: the sample document is only 2 chunks at 1000 tokens, so this is a smoke test of the pipeline, not a benchmark; a harder test would use several longer documents or smaller chunks.

---

## Remarks (limits, trade-offs, next steps)

- **Small eval document:** the sample handbook is about 2,000 tokens, so it becomes only a few 1000-token chunks, which makes retrieval easy. A real test would need longer and multiple documents. Re-running with `CHUNK_SIZE=300` makes retrieval harder and is a useful sanity check.
- **Why Pinecone over Qdrant:** Qdrant Cloud was the first choice (built-in MMR, open source), but its free cluster now requires a payment method on file. Pinecone's Starter plan didn't, and the vector-store layer is a single module (`app/vectorstore.py`), so switching was a one-file change.
- **Free-tier limits shaped the input size.** Vercel functions can have a short cold start after inactivity (a few seconds). The tightest limits are per-minute tokens:

  | Provider (free tier) | Limit that matters | How the app handles it |
  |---|---|---|
  | Gemini embeddings | ~30k tokens/min | Chunks are embedded in batches under a 25k-token budget; a second batch waits for the next minute; 429s are retried after Gemini's `retryDelay`. Documents are capped at **30k tokens (~20 pages)** so ingestion stays around a minute. |
  | Groq LLM | per-minute token limit; each question sends ~2–5k tokens | On a 429 the app waits for Groq's `retry-after` (up to 20 s) and retries once; otherwise it shows a clear "wait and retry" message. The eval script pauses 25 s between questions. |
  | Cohere Rerank (trial) | ~10 calls/min, 1,000 calls/month | One call per question, well within limits. |

  For production: paid tiers, plus a background ingestion queue (upload returns a job ID, chunks are embedded asynchronously with progress) instead of size caps.
- **Model retirement:** Groq retired `llama-3.3-70b-versatile` in August 2026, during development. The model is a single env var (`LLM_MODEL`), so switching to Groq's recommended replacement `openai/gpt-oss-120b` needed no code change beyond sending `reasoning_effort` for gpt-oss models.
- **Shared index:** all users write to one index and namespace. The UI filters queries to the documents added in the current browser by default, but there is no auth, so anyone could query everything by unticking the box. For production: per-user namespaces or tenant IDs plus authentication.
- **MMR is computed in the app**, on vectors returned by Pinecone (`include_values=True`), so the λ trade-off is explicit and easy to tune.
- **Cost figures are estimates** from list prices in `app/config.py`; on free tiers the real cost is zero.
- **Chunking is token-based, not structure-aware.** Chunks can start mid-sentence; the overlap reduces the impact. Next: split on paragraph and sentence boundaries first.
- **PDFs:** text-based PDFs only. Scanned PDFs would need an OCR step (e.g. Docling or Tesseract) before chunking; the extracted text would feed straight into the existing chunker.
- **Next steps:** hybrid search (BM25 + vectors), streaming answers, a query cache, Ragas metrics (faithfulness, context precision), and LangSmith or OpenTelemetry tracing.

## Project Structure

```
app/
  main.py         FastAPI routes, pipeline orchestration, timings, cost estimate
  config.py       all settings (env-overridable)
  chunker.py      token sliding-window chunker + section detection
  embeddings.py   Gemini embeddings (REST, batched, retry)
  vectorstore.py  Pinecone index setup, idempotent upsert, search
  mmr.py          Maximal Marginal Relevance
  reranker.py     Cohere Rerank
  llm.py          grounded prompt, Groq call, citation parsing
  static/         frontend (HTML/CSS/JS, no build step)
eval/
  gold_set.json        5 Q/A pairs + 1 out-of-scope question
  sample_doc.md        fictional library handbook used by the eval
  demo_metro_guide.txt second fictional document for multi-document demos
  run_eval.py          eval script (retrieval hit, answer correctness, citation check)
  results.md           latest eval output from the live deployment
main.py           Vercel entrypoint (re-exports app.main:app)
Dockerfile, render.yaml   container / Render alternative
.env.example      required and optional environment variables
```

## Attribution

Uses the REST APIs of Google Gemini, Cohere and Groq, the official `pinecone` Python SDK, FastAPI, tiktoken and pypdf. The two sample documents in `eval/` are fictional and were written for testing.
