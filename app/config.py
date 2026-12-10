"""Settings, all overridable via environment variables."""
import os

from dotenv import load_dotenv

load_dotenv()


def _int(name: str, default: int) -> int:
    return int(os.getenv(name, default))


def _float(name: str, default: float) -> float:
    return float(os.getenv(name, default))


# API keys (server-side only)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY", "")
COHERE_API_KEY = os.getenv("COHERE_API_KEY", "")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-001")
EMBED_DIM = _int("EMBED_DIM", 768)
EMBED_BATCH = _int("EMBED_BATCH", 100)
# Gemini free tier is ~30k tokens/min
EMBED_TPM_BUDGET = _int("EMBED_TPM_BUDGET", 25_000)

PINECONE_INDEX = os.getenv("PINECONE_INDEX", "mini-rag-chunks")
PINECONE_NAMESPACE = os.getenv("PINECONE_NAMESPACE", "default")
PINECONE_CLOUD = os.getenv("PINECONE_CLOUD", "aws")
PINECONE_REGION = os.getenv("PINECONE_REGION", "us-east-1")

# chunk sizes are in tokens (cl100k_base)
CHUNK_SIZE = _int("CHUNK_SIZE", 1000)
CHUNK_OVERLAP = _int("CHUNK_OVERLAP", 120)

RETRIEVE_K = _int("RETRIEVE_K", 20)
MMR_K = _int("MMR_K", 8)
MMR_LAMBDA = _float("MMR_LAMBDA", 0.6)  # 1 = relevance only, 0 = diversity only
RERANK_MODEL = os.getenv("RERANK_MODEL", "rerank-v3.5")
RERANK_TOP_N = _int("RERANK_TOP_N", 4)
MIN_RERANK_SCORE = _float("MIN_RERANK_SCORE", 0.10)  # skip the LLM below this

LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")
# gpt-oss reasoning tokens count toward this
LLM_MAX_TOKENS = _int("LLM_MAX_TOKENS", 2000)
LLM_REASONING_EFFORT = os.getenv("LLM_REASONING_EFFORT", "low")
LLM_TEMPERATURE = _float("LLM_TEMPERATURE", 0.1)

# rough list prices (USD), only for the cost estimate in the UI
PRICE_EMBED_PER_M = _float("PRICE_EMBED_PER_M", 0.15)
PRICE_LLM_IN_PER_M = _float("PRICE_LLM_IN_PER_M", 0.15)
PRICE_LLM_OUT_PER_M = _float("PRICE_LLM_OUT_PER_M", 0.60)
PRICE_RERANK_PER_1K = _float("PRICE_RERANK_PER_1K", 2.00)  # per 1k searches

MAX_TEXT_CHARS = _int("MAX_TEXT_CHARS", 150_000)
MAX_DOC_TOKENS = _int("MAX_DOC_TOKENS", 30_000)
MAX_UPLOAD_BYTES = _int("MAX_UPLOAD_BYTES", 2_000_000)


def missing_keys() -> list[str]:
    required = {
        "GEMINI_API_KEY": GEMINI_API_KEY,
        "PINECONE_API_KEY": PINECONE_API_KEY,
        "COHERE_API_KEY": COHERE_API_KEY,
        "GROQ_API_KEY": GROQ_API_KEY,
    }
    return [name for name, value in required.items() if not value]


def public_settings() -> dict:
    return {
        "embed_model": EMBED_MODEL,
        "embed_dim": EMBED_DIM,
        "vector_db": "pinecone",
        "index": PINECONE_INDEX,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "retrieve_k": RETRIEVE_K,
        "mmr_k": MMR_K,
        "mmr_lambda": MMR_LAMBDA,
        "rerank_model": RERANK_MODEL,
        "rerank_top_n": RERANK_TOP_N,
        "min_rerank_score": MIN_RERANK_SCORE,
        "llm_model": LLM_MODEL,
    }
