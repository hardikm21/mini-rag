"use strict";

const $ = (id) => document.getElementById(id);
const STORE_KEY = "mini-rag-docs";

// ---------- session documents (kept in localStorage, wrapped in try/catch) ----------
function loadDocs() {
  try { return JSON.parse(localStorage.getItem(STORE_KEY) || "[]"); } catch { return []; }
}
function saveDocs(docs) {
  try { localStorage.setItem(STORE_KEY, JSON.stringify(docs)); } catch { /* storage unavailable */ }
}
let docs = loadDocs();

function renderDocs() {
  const list = $("doc-list");
  list.replaceChildren();
  if (!docs.length) {
    const li = document.createElement("li");
    li.className = "muted";
    li.textContent = "None yet.";
    list.append(li);
    return;
  }
  for (const d of docs) {
    const li = document.createElement("li");
    li.textContent = d.title + " ";
    const meta = document.createElement("span");
    meta.className = "meta";
    meta.textContent = `· ${d.chunks} chunk${d.chunks === 1 ? "" : "s"} · ${d.tokens} tokens`;
    li.append(meta);
    list.append(li);
  }
}

function addDoc(result) {
  docs = docs.filter((d) => d.doc_id !== result.doc_id);
  docs.unshift({ doc_id: result.doc_id, title: result.title, chunks: result.chunks, tokens: result.tokens });
  saveDocs(docs);
  renderDocs();
}

// ---------- helpers ----------
function setStatus(el, msg, kind = "") {
  el.textContent = msg;
  el.className = "status" + (kind ? " " + kind : "");
}

function escapeHtml(s) {
  return s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

async function api(path, options) {
  const res = await fetch(path, options);
  let body = null;
  try { body = await res.json(); } catch { /* non-JSON error */ }
  if (!res.ok) {
    let detail = body && body.detail;
    if (Array.isArray(detail)) detail = detail.map((d) => d.msg).join("; ");
    throw new Error(detail || `Request failed (${res.status})`);
  }
  return body;
}

const fmtMs = (v) => (v === undefined ? "–" : v >= 1000 ? (v / 1000).toFixed(2) + " s" : Math.round(v) + " ms");
const fmtUsd = (v) => "$" + (v || 0).toFixed(6);

// ---------- settings banner ----------
async function loadSettings() {
  try {
    const h = await api("/api/health");
    const s = h.settings;
    let text = `Chunks ${s.chunk_size} tokens / ${s.chunk_overlap} overlap · top-${s.retrieve_k} → MMR ${s.mmr_k} (λ=${s.mmr_lambda}) → rerank top-${s.rerank_top_n} · ${s.llm_model}`;
    if (h.missing_env.length) text += ` · ⚠ missing server config: ${h.missing_env.join(", ")}`;
    $("pipeline").textContent = text;
  } catch (e) {
    $("pipeline").textContent = "Could not load server settings.";
  }
}

// ---------- ingest ----------
async function ingestText() {
  const status = $("ingest-status");
  const text = $("text").value.trim();
  if (!text) { setStatus(status, "Paste some text first.", "error"); return; }
  const btn = $("ingest-btn");
  btn.disabled = true;
  setStatus(status, "Chunking, embedding and storing…");
  try {
    const r = await api("/api/ingest", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, title: $("title").value.trim() || null }),
    });
    addDoc(r);
    $("text").value = "";
    $("title").value = "";
    setStatus(status, `Added "${r.title}": ${r.chunks} chunks in ${fmtMs(r.timings.total_ms)} (est. ${fmtUsd(r.est_cost_usd)})`, "ok");
  } catch (e) {
    setStatus(status, e.message, "error");
  } finally {
    btn.disabled = false;
  }
}

async function uploadFile(file) {
  const status = $("ingest-status");
  const form = new FormData();
  form.append("file", file);
  const title = $("title").value.trim();
  if (title) form.append("title", title);
  setStatus(status, `Uploading ${file.name}…`);
  try {
    const r = await api("/api/upload", { method: "POST", body: form });
    addDoc(r);
    $("title").value = "";
    setStatus(status, `Added "${r.title}": ${r.chunks} chunks in ${fmtMs(r.timings.total_ms)}`, "ok");
  } catch (e) {
    setStatus(status, e.message, "error");
  } finally {
    $("file").value = "";
  }
}

// ---------- query ----------
function renderAnswer(r) {
  const answer = $("answer");
  answer.className = "answer" + (r.no_answer ? " none" : "");
  // Escape first, then turn [n] into links to the matching source card.
  answer.innerHTML = escapeHtml(r.answer).replace(/\[(\d+)\]/g, (m, n) =>
    `<a class="cite" href="#src-${n}" data-n="${n}">[${n}]</a>`);

  const t = r.timings || {};
  const u = r.usage || {};
  const parts = [
    ["Total", fmtMs(t.total_ms)],
    ["Embed", fmtMs(t.embed_ms)],
    ["Retrieve", fmtMs(t.retrieve_ms)],
    ["Rerank", fmtMs(t.rerank_ms)],
    ["LLM", fmtMs(t.llm_ms)],
    ["Tokens in/out", `${u.llm_prompt_tokens || 0} / ${u.llm_completion_tokens || 0}`],
    ["Est. cost", fmtUsd(r.est_cost_usd)],
    ["Candidates", `${r.retrieved} → ${(r.sources || []).length}`],
  ];
  const metrics = $("metrics");
  metrics.replaceChildren();
  for (const [k, v] of parts) {
    const span = document.createElement("span");
    span.innerHTML = `${escapeHtml(k)}: <b>${escapeHtml(String(v))}</b>`;
    metrics.append(span);
  }

  const list = $("sources");
  list.replaceChildren();
  if (!r.sources || !r.sources.length) {
    const li = document.createElement("li");
    li.className = "muted";
    li.textContent = "No passages retrieved. Add a document first.";
    list.append(li);
  }
  for (const s of r.sources || []) {
    const li = document.createElement("li");
    li.id = `src-${s.n}`;
    if (s.cited) li.classList.add("cited");
    li.innerHTML = `
      <div class="src-head">
        <span><span class="badge ${s.cited ? "" : "unused"}">${s.n}</span>${escapeHtml(s.title)} · ${escapeHtml(s.section)} · chunk ${s.position}</span>
        <span class="src-scores">rerank ${s.rerank_score.toFixed(3)} · vector ${s.vector_score.toFixed(3)}${s.cited ? "" : " · not cited"}</span>
      </div>
      <div class="src-text">${escapeHtml(s.text)}</div>`;
    list.append(li);
  }
  $("answer-box").hidden = false;
}

async function ask(event) {
  event.preventDefault();
  const q = $("query").value.trim();
  const status = $("query-status");
  if (!q) { setStatus(status, "Type a question.", "error"); return; }
  const btn = $("ask-btn");
  btn.disabled = true;
  setStatus(status, "Retrieving, reranking and answering…");
  const scoped = $("scope").checked && docs.length;
  try {
    const r = await api("/api/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query: q, doc_ids: scoped ? docs.map((d) => d.doc_id) : null }),
    });
    renderAnswer(r);
    setStatus(status, "");
  } catch (e) {
    setStatus(status, e.message, "error");
  } finally {
    btn.disabled = false;
  }
}

// Highlight a source card when its citation is clicked.
document.addEventListener("click", (e) => {
  const a = e.target.closest(".cite");
  if (!a) return;
  const card = $(`src-${a.dataset.n}`);
  if (!card) return;
  card.classList.add("flash");
  setTimeout(() => card.classList.remove("flash"), 1200);
});

$("ingest-btn").addEventListener("click", ingestText);
$("file").addEventListener("change", (e) => { if (e.target.files[0]) uploadFile(e.target.files[0]); });
$("query-form").addEventListener("submit", ask);
renderDocs();
loadSettings();
