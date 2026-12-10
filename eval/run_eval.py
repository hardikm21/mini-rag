"""Minimal evaluation against a running Mini RAG server.

Usage:
    python eval/run_eval.py                       # local server on :8000
    python eval/run_eval.py https://your-app.onrender.com
    python eval/run_eval.py https://your-app.onrender.com 10   # custom pause (s) between questions

For each gold question it checks three things separately, so a failure can be
traced to retrieval or to generation:
  - retrieval hit : a passage given to the LLM contains the evidence sentence (recall@top_n)
  - answer correct: the answer contains every expected fact (alternatives separated by |)
  - citation ok   : at least one cited passage contains the evidence sentence
Out-of-scope questions pass only if the app returns its no-answer response.
Results are printed and written to eval/results.md.
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import httpx

HERE = Path(__file__).parent
BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000").rstrip("/")
# Pause between questions so the free-tier LLM token-per-minute limit is not hit.
PAUSE_S = float(sys.argv[2]) if len(sys.argv) > 2 else 25


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).lower()


def contains_all(answer: str, terms: list[str]) -> bool:
    a = norm(answer)
    return all(any(alt.lower() in a for alt in term.split("|")) for term in terms)


def main() -> None:
    gold = json.loads((HERE / "gold_set.json").read_text(encoding="utf-8"))
    doc = (HERE / "sample_doc.md").read_text(encoding="utf-8")

    with httpx.Client(timeout=120) as http:
        r = http.post(f"{BASE}/api/ingest", json={"text": doc, "title": "Kestrel Valley Library Handbook",
                                                 "source": "eval/sample_doc.md"})
        r.raise_for_status()
        ingest = r.json()
        doc_id = ingest["doc_id"]
        print(f"Ingested {ingest['chunks']} chunks ({ingest['tokens']} tokens), doc_id={doc_id}\n")

        rows = []
        for n, item in enumerate(gold):
            if n:
                time.sleep(PAUSE_S)
            res = http.post(f"{BASE}/api/query", json={"query": item["question"], "doc_ids": [doc_id]})
            res.raise_for_status()
            out = res.json()
            sources = out.get("sources", [])

            if item.get("expect_no_answer"):
                retrieval_hit = None
                citation_ok = None
                correct = bool(out["no_answer"])
            else:
                ev = norm(item["evidence"])
                retrieval_hit = any(ev in norm(s["text"]) for s in sources)
                citation_ok = any(ev in norm(s["text"]) for s in sources if s["cited"])
                correct = (not out["no_answer"]) and contains_all(out["answer"], item["must_contain"])

            rows.append({
                "id": item["id"],
                "question": item["question"],
                "retrieval_hit": retrieval_hit,
                "correct": correct,
                "citation_ok": citation_ok,
                "top_rerank": out.get("top_rerank_score"),
                "ms": out["timings"].get("total_ms"),
                "answer": out["answer"],
            })
            print(f"Q{item['id']}: {'PASS' if correct else 'FAIL'}  {item['question']}")
            print(f"     -> {out['answer'][:200]}\n")

    in_scope = [r for r in rows if r["retrieval_hit"] is not None]
    recall = sum(r["retrieval_hit"] for r in in_scope) / len(in_scope)
    cite = sum(r["citation_ok"] for r in in_scope) / len(in_scope)
    success = sum(r["correct"] for r in rows) / len(rows)
    avg_ms = sum(r["ms"] or 0 for r in rows) / len(rows)

    def mark(v):
        return "n/a" if v is None else ("✅" if v else "❌")

    lines = [
        "# Evaluation results",
        "",
        f"Server: `{BASE}` · document chunks: {ingest['chunks']}",
        "",
        "| # | Question | Retrieval hit | Answer correct | Citation ok | Top rerank | Latency |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        top = f"{r['top_rerank']:.3f}" if r["top_rerank"] is not None else "–"
        lines.append(f"| {r['id']} | {r['question']} | {mark(r['retrieval_hit'])} | {mark(r['correct'])} | "
                     f"{mark(r['citation_ok'])} | {top} | {r['ms']:.0f} ms |")
    lines += [
        "",
        f"- **Retrieval recall@top-n:** {recall:.0%} (evidence passage reached the LLM)",
        f"- **Citation accuracy:** {cite:.0%} (a cited passage contains the evidence)",
        f"- **Answer success rate:** {success:.0%} ({sum(r['correct'] for r in rows)}/{len(rows)}, incl. 1 out-of-scope question)",
        f"- **Average latency:** {avg_ms:.0f} ms",
    ]
    report = "\n".join(lines) + "\n"
    (HERE / "results.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
