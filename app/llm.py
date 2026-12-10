"""Grounded answer generation with inline [n] citations (Groq, OpenAI-compatible API)."""
from __future__ import annotations

import logging
import re
import time

import httpx

from . import config
from .errors import ServiceError

log = logging.getLogger(__name__)
_URL = "https://api.groq.com/openai/v1/chat/completions"
NO_ANSWER_TOKEN = "NO_ANSWER"

SYSTEM_PROMPT = f"""You answer questions using ONLY the numbered context passages provided.
Rules:
- Cite sources with square-bracket numbers only, exactly like [1] or [2][3], placed at the end of the sentence they support.
  Never use any other citation style (no 【】 brackets, no line numbers, no "Source:" lines).
- Every sentence that states a fact needs at least one citation. Never cite a passage that does not support the sentence.
- Include every relevant detail the passages give for the question (e.g. if two systems are named, name both).
- Never use outside knowledge.
- If the passages do not contain the answer, reply with exactly: {NO_ANSWER_TOKEN}
- Be concise: a few sentences, or a short list if the question asks for several items.

Example: "Employees get 18 days of annual leave [1]. Unused days can be carried forward up to 10 days [2]."
"""

_CITE_RE = re.compile(r"\[(\d+)\]")
# Other citation styles models sometimes emit, e.g. 【1†L31-L33】, 【2】, [1†source], [1, 2]
_ALT_CITE_RE = re.compile(r"[【\[]\s*(\d+(?:\s*,\s*\d+)*)\s*(?:†[^】\]]*)?[】\]]")


def normalise_citations(text: str) -> str:
    """Rewrite any bracketed citation variant into the canonical [n][m] form."""
    def repl(m: re.Match) -> str:
        nums = [n.strip() for n in m.group(1).split(",")]
        return "".join(f"[{n}]" for n in nums)
    text = _ALT_CITE_RE.sub(repl, text)
    return re.sub(r"[ \t]+(\[\d+\])", r" \1", text)


def build_user_prompt(query: str, passages: list[dict]) -> str:
    parts = ["Context passages:"]
    for i, p in enumerate(passages, start=1):
        header = f"[{i}] (source: {p['title']} | section: {p['section']})"
        parts.append(f"{header}\n{p['text']}")
    parts.append(f"Question: {query}")
    return "\n\n".join(parts)


def _payload(query: str, passages: list[dict]) -> dict:
    payload = {
        "model": config.LLM_MODEL,
        "temperature": config.LLM_TEMPERATURE,
        "max_completion_tokens": config.LLM_MAX_TOKENS,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(query, passages)},
        ],
    }
    if "gpt-oss" in config.LLM_MODEL:
        # Grounded Q&A needs little reasoning: low effort is faster and uses fewer tokens.
        payload["reasoning_effort"] = config.LLM_REASONING_EFFORT
    return payload


def _post(payload: dict) -> httpx.Response:
    try:
        return httpx.post(
            _URL,
            headers={"Authorization": f"Bearer {config.GROQ_API_KEY}"},
            json=payload,
            timeout=60,
        )
    except httpx.HTTPError as exc:
        raise ServiceError("Groq LLM", str(exc)) from exc


def answer(query: str, passages: list[dict]) -> dict:
    if not config.GROQ_API_KEY:
        raise ServiceError("Groq LLM", "GROQ_API_KEY is not set", 500)
    payload = _payload(query, passages)
    resp = _post(payload)
    if resp.status_code == 429:
        # Free tier: tokens-per-minute limit. Wait as long as Groq asks (capped) and retry once.
        try:
            wait = float(resp.headers.get("retry-after", "10"))
        except ValueError:
            wait = 10.0
        if wait <= 20:
            log.warning("Groq rate limited, retrying in %.0fs", wait)
            time.sleep(wait + 0.5)
            resp = _post(payload)
        if resp.status_code == 429:
            raise ServiceError("Groq LLM", "free-tier rate limit reached. Wait about 30 seconds and ask again.", 429)
    if resp.status_code != 200:
        raise ServiceError("Groq LLM", f"HTTP {resp.status_code}: {resp.text[:300]}")

    data = resp.json()
    # gpt-oss returns its reasoning in a separate field; only the content is the answer.
    text = normalise_citations((data["choices"][0]["message"].get("content") or "").strip())
    usage = data.get("usage", {})
    if not text and data["choices"][0].get("finish_reason") == "length":
        raise ServiceError("Groq LLM", "the model used its whole token budget on reasoning; raise LLM_MAX_TOKENS")
    no_answer = text.startswith(NO_ANSWER_TOKEN) or not text

    cited = sorted({int(n) for n in _CITE_RE.findall(text) if 1 <= int(n) <= len(passages)})
    # Strip citation numbers that point at passages that do not exist.
    text = _CITE_RE.sub(lambda m: m.group(0) if 1 <= int(m.group(1)) <= len(passages) else "", text)

    return {
        "text": text,
        "no_answer": no_answer,
        "cited": cited,
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
    }
