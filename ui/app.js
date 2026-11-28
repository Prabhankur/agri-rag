/* Agri-RAG local UI — vanilla JS, no build step. Talks to scripts/local_rag_server.py */
"use strict";

// ------------------------------------------------------------------ helpers
const $ = (sel, el = document) => el.querySelector(sel);
const $$ = (sel, el = document) => [...el.querySelectorAll(sel)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const escRe = (s) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
const fmt = (n) => (typeof n === "number" ? n.toLocaleString("en-IN") : n ?? "–");
const cap = (s) => String(s || "").replace(/\b\w/g, (m) => m.toUpperCase());

const ICON = {
  leaf: '<svg viewBox="0 0 24 24"><path d="M11 20A7 7 0 0 1 4 13c0-6 5-9 16-9 0 11-3 16-9 16Z"/><path d="M4 20c4-6 8-8 12-10"/></svg>',
  bug: '<svg viewBox="0 0 24 24"><rect x="8" y="6" width="8" height="14" rx="4"/><path d="M12 20v-8M8 10H4m4 4H3m5 4H4m12-8h4m-4 4h5m-5 4h4M9 6l-2-3m8 3 2-3"/></svg>',
  drop: '<svg viewBox="0 0 24 24"><path d="M12 3s7 7.5 7 12a7 7 0 0 1-14 0c0-4.5 7-12 7-12Z"/></svg>',
  sprout: '<svg viewBox="0 0 24 24"><path d="M12 21v-9m0 0c0-4 3-7 8-7 0 4-3 7-8 7Zm0 0C12 8 9 5 4 5c0 4 3 7 8 7Z"/></svg>',
  globe: '<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="9"/><path d="M3 12h18M12 3a14 14 0 0 1 0 18M12 3a14 14 0 0 0 0 18"/></svg>',
  book: '<svg viewBox="0 0 24 24"><path d="M4 19.5V5a2 2 0 0 1 2-2h13v16H6a2 2 0 0 0-2 2Zm0 0A2 2 0 0 0 6 21.5h13"/></svg>',
  spark: '<svg viewBox="0 0 24 24"><path d="M12 3v4m0 10v4M3 12h4m10 0h4M6 6l2.5 2.5m7 7L18 18M6 18l2.5-2.5m7-7L18 6"/></svg>',
  info: '<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="9"/><path d="M12 11v5m0-8h.01"/></svg>',
  warn: '<svg viewBox="0 0 24 24"><path d="M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0ZM12 9v4m0 4h.01"/></svg>',
  x: '<svg viewBox="0 0 24 24"><path d="M6 6l12 12M18 6 6 18"/></svg>',
  expand: '<svg viewBox="0 0 24 24"><path d="m6 9 6 6 6-6"/></svg>',
  collapse: '<svg viewBox="0 0 24 24"><path d="m18 15-6-6-6 6"/></svg>',
  layers: '<svg viewBox="0 0 24 24"><path d="m12 3 9 5-9 5-9-5 9-5Z"/><path d="m3 13 9 5 9-5"/></svg>',
  page: '<svg viewBox="0 0 24 24"><path d="M14 3H6a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V9l-6-6Z"/><path d="M14 3v6h6M8 13h8M8 17h5"/></svg>',
  copy: '<svg viewBox="0 0 24 24"><rect x="9" y="9" width="12" height="12" rx="2"/><path d="M5 15V5a2 2 0 0 1 2-2h10"/></svg>',
  left: '<svg viewBox="0 0 24 24"><path d="m15 18-6-6 6-6"/></svg>',
  right: '<svg viewBox="0 0 24 24"><path d="m9 18 6-6-6-6"/></svg>',
  search: '<svg viewBox="0 0 24 24"><circle cx="11" cy="11" r="7"/><path d="m20 20-3.5-3.5"/></svg>',
  clock: '<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/></svg>',
  filter: '<svg viewBox="0 0 24 24"><path d="M3 5h18l-7 8v6l-4 2v-8L3 5Z"/></svg>',
};

const COLLECTION_LABELS = {
  Anual_reports: "Annual reports",
  Indian_farming: "Indian Farming",
  Report: "Reports",
  books: "Books",
  indian_horticulture: "Indian Horticulture",
  traditional_knowledge_in_agriculture: "Traditional knowledge",
};
const prettyCollection = (c) => COLLECTION_LABELS[c] || cap(String(c || "").replace(/_/g, " "));

const ENTITY_LABELS = {
  crops: "Crop", pests: "Pest", diseases: "Disease", pesticides: "Pesticide",
  fertilizers: "Fertilizer", locations: "Place", seasons: "Season",
};

const EXAMPLES = [
  { tag: "Pest control", icon: "bug", q: "How to control stem borer in rice?" },
  { tag: "Disease", icon: "leaf", q: "Yellow rust management in wheat" },
  { tag: "हिन्दी", icon: "globe", q: "धान में तना छेदक का नियंत्रण कैसे करें?" },
  { tag: "Irrigation", icon: "drop", q: "Benefits of drip irrigation for vegetable crops" },
  { tag: "Nutrients", icon: "sprout", q: "Integrated nutrient management for maize" },
  { tag: "Hinglish", icon: "book", q: "aam ke ped me phal girne ki samasya ka upay" },
];

const STOP = new Set("what which when where with from that this have does into your about their there these those shall should would could control management how kaise karein karen kya hai ".split(" "));

// ------------------------------------------------------------------ state
const PREFS_KEY = "agri-rag-ui:v1";
const state = {
  info: null,
  ready: false,
  filters: { crops: [], states: [], seasons: [], collections: [], min_year: null },
  auto: true, llm: true, rerank: false, topK: 5, lang: "auto",
  recent: [],
  busy: false,
  turn: 0,
  docs: null,
  libCollection: "all",
};

function loadPrefs() {
  try {
    const p = JSON.parse(localStorage.getItem(PREFS_KEY) || "{}");
    Object.assign(state.filters, p.filters || {});
    for (const k of ["auto", "llm", "rerank", "topK", "lang", "recent"]) if (k in p) state[k] = p[k];
  } catch { /* ignore corrupt prefs */ }
}
function savePrefs() {
  const { filters, auto, llm, rerank, topK, lang, recent } = state;
  localStorage.setItem(PREFS_KEY, JSON.stringify({ filters, auto, llm, rerank, topK, lang, recent }));
}

async function api(path, body) {
  const opts = body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  const res = await fetch(path, opts);
  let data = null;
  try { data = await res.json(); } catch { /* non-JSON */ }
  if (!res.ok) {
    let msg = data?.detail ?? `${res.status} ${res.statusText}`;
    if (Array.isArray(msg)) msg = msg.map((e) => `${(e.loc || []).slice(1).join(".")}: ${e.msg}`).join("; ");
    throw new Error(msg);
  }
  return data;
}

function toast(msg) {
  const t = $("#toast");
  t.textContent = msg;
  t.hidden = false;
  clearTimeout(toast._t);
  toast._t = setTimeout(() => (t.hidden = true), 2600);
}

// ------------------------------------------------------------------ boot
document.addEventListener("DOMContentLoaded", () => {
  loadPrefs();
  bindSidebar();
  bindComposer();
  bindNav();
  bindDrawer();
  renderExamples();
  syncControls();
  renderRecent();
  loadInfo();
});

async function loadInfo() {
  const status = $("#status");
  try {
    const info = await api("/api/info");
    if (info.ready === false) {
      if (info.error) {
        status.className = "status err";
        $(".status-text", status).textContent = "Failed to load";
        $("#indexCard").innerHTML = `<div>Index failed to load.<br><small>${esc(info.error)}</small></div>`;
        return;
      }
      status.className = "status";
      $(".status-text", status).textContent = info.stage || "Loading index…";
      $("#send").disabled = true;
      setTimeout(loadInfo, 1500);
      return;
    }
    state.info = info;
    state.ready = true;
    $("#send").disabled = state.busy;
    status.className = "status ok";
    $(".status-text", status).textContent = `Ready · ${fmt(info.index.vectors)} passages · ${info.device.toUpperCase()}`;
    $("#heroDocs").textContent = `${fmt(info.index.documents)} verified`;
    $("#cropList").innerHTML = info.vocabulary.crops.map((c) => `<option value="${esc(c)}">`).join("");
    $("#stateList").innerHTML = info.vocabulary.states.map((c) => `<option value="${esc(c)}">`).join("");
    renderCollections(info.index.per_collection || {});
    renderIndexCard(info);
    const hint = $("#llmHint");
    hint.textContent = info.llm.available ? info.llm.provider : "no API key";
    hint.title = info.llm.available ? `${info.llm.provider} · ${info.llm.model}` : "Set GEMINI_API_KEY or DEEPSEEK_API_KEY in .env and restart the server";
  } catch (e) {
    status.className = "status err";
    $(".status-text", status).textContent = "Server offline";
    $("#indexCard").innerHTML = `<div>Cannot reach the server.<br><small>${esc(e.message)}</small></div>`;
  }
}

function renderIndexCard(info) {
  const i = info.index;
  $("#indexCard").innerHTML = `
    <div class="stats">
      <div><div class="big">${fmt(i.documents)}</div>documents</div>
      <div><div class="big">${fmt(i.vectors)}</div>passages</div>
    </div>
    <div class="meta">
      <span>${esc(i.embedding_model)} · ${i.dimension}-d</span>
      <span>FAISS HNSW + BM25</span>
      <span>loaded in ${info.load_seconds}s</span>
    </div>`;
}

// ------------------------------------------------------------------ sidebar / filters
function bindSidebar() {
  const sb = $("#sidebar"), scrim = $("#scrim");
  const open = () => { sb.classList.add("open"); scrim.hidden = false; };
  const close = () => { sb.classList.remove("open"); scrim.hidden = true; };
  $("#openSidebar").onclick = open;
  $("#closeSidebar").onclick = close;
  scrim.onclick = close;

  $$(".chip-input").forEach((box) => {
    const key = box.dataset.key;
    const input = $("input", box);
    const add = () => {
      const v = input.value.trim().toLowerCase();
      if (v && !state.filters[key].includes(v) && state.filters[key].length < 10) {
        state.filters[key].push(v);
        onFiltersChanged();
      }
      input.value = "";
    };
    input.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === ",") { e.preventDefault(); add(); }
      else if (e.key === "Backspace" && !input.value && state.filters[key].length) { state.filters[key].pop(); onFiltersChanged(); }
    });
    input.addEventListener("change", () => { if (input.value) add(); }); // datalist pick
    input.addEventListener("blur", () => { if (input.value) add(); });
    box.addEventListener("click", (e) => {
      const rm = e.target.closest("[data-remove]");
      if (rm) { state.filters[key] = state.filters[key].filter((x) => x !== rm.dataset.remove); onFiltersChanged(); }
      else input.focus();
    });
  });

  $("#seasons").addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b) return;
    const s = b.dataset.season, list = state.filters.seasons;
    state.filters.seasons = list.includes(s) ? list.filter((x) => x !== s) : [...list, s];
    onFiltersChanged();
  });
  $("#collections").addEventListener("change", () => {
    state.filters.collections = $$("#collections input:checked").map((i) => i.value);
    onFiltersChanged();
  });
  $("#minYear").addEventListener("change", (e) => {
    const y = parseInt(e.target.value, 10);
    state.filters.min_year = y >= 1900 && y <= 2100 ? y : null;
    onFiltersChanged();
  });
  $("#clearFilters").onclick = () => {
    state.filters = { crops: [], states: [], seasons: [], collections: [], min_year: null };
    onFiltersChanged();
  };
  $("#autoFilters").onchange = (e) => { state.auto = e.target.checked; savePrefs(); };
  $("#useLlm").onchange = (e) => { state.llm = e.target.checked; savePrefs(); };
  $("#useRerank").onchange = (e) => {
    state.rerank = e.target.checked; savePrefs();
    if (state.rerank && !state.info?.reranker?.loaded) toast("The reranker model (~570 MB) downloads on first use.");
  };
  $("#answerLang").onchange = (e) => { state.lang = e.target.value; savePrefs(); };
  $("#topK").onchange = (e) => { state.topK = parseInt(e.target.value, 10); savePrefs(); };
  $("#clearRecent").onclick = () => { state.recent = []; savePrefs(); renderRecent(); };
  $("#recentList").addEventListener("click", (e) => {
    const b = e.target.closest("button[data-q]"); if (!b) return;
    $("#sidebar").classList.remove("open"); $("#scrim").hidden = true;
    showView("ask"); ask(b.dataset.q);
  });
}

function renderCollections(per) {
  const box = $("#collections");
  box.innerHTML = Object.entries(per).sort((a, b) => b[1] - a[1]).map(([c, n]) => `
    <label class="check"><input type="checkbox" value="${esc(c)}" ${state.filters.collections.includes(c) ? "checked" : ""}>
    <span>${esc(prettyCollection(c))}</span><span class="count">${n}</span></label>`).join("");
}

function onFiltersChanged() { savePrefs(); syncControls(); }

function syncControls() {
  $$(".chip-input").forEach((box) => {
    const key = box.dataset.key;
    $(".chips", box).innerHTML = state.filters[key].map((v) =>
      `<span class="chip">${esc(v)}<button type="button" data-remove="${esc(v)}" aria-label="Remove ${esc(v)}">${ICON.x}</button></span>`).join("");
  });
  $$("#seasons button").forEach((b) => b.classList.toggle("on", state.filters.seasons.includes(b.dataset.season)));
  $$("#collections input").forEach((i) => (i.checked = state.filters.collections.includes(i.value)));
  $("#minYear").value = state.filters.min_year ?? "";
  $("#autoFilters").checked = state.auto;
  $("#useLlm").checked = state.llm;
  $("#useRerank").checked = state.rerank;
  $("#answerLang").value = state.lang;
  $("#topK").value = String(state.topK);
  renderActiveFilters();
}

function renderActiveFilters() {
  const f = state.filters, tags = [];
  const t = (label, key, value) => tags.push(
    `<span class="tag amber">${ICON.filter}<span class="k">${label}</span> <b>${esc(value)}</b>
     <button type="button" data-key="${key}" data-value="${esc(value)}" aria-label="Remove filter">${ICON.x}</button></span>`);
  f.crops.forEach((v) => t("Crop", "crops", v));
  f.states.forEach((v) => t("State", "states", v));
  f.seasons.forEach((v) => t("Season", "seasons", v));
  f.collections.forEach((v) => t("In", "collections", prettyCollection(v)));
  if (f.min_year) t("From", "min_year", f.min_year);
  const box = $("#activeFilters");
  box.innerHTML = tags.join("");
  box.onclick = (e) => {
    const b = e.target.closest("button[data-key]"); if (!b) return;
    const { key, value } = b.dataset;
    if (key === "min_year") f.min_year = null;
    else if (key === "collections") f.collections = f.collections.filter((c) => prettyCollection(c) !== value);
    else f[key] = f[key].filter((x) => String(x) !== value);
    onFiltersChanged();
  };
}

function renderRecent() {
  const ul = $("#recentList");
  ul.innerHTML = state.recent.length
    ? state.recent.map((q) => `<li><button data-q="${esc(q)}" title="${esc(q)}">${esc(q)}</button></li>`).join("")
    : `<li class="empty">Your questions will appear here.</li>`;
}

function pushRecent(q) {
  state.recent = [q, ...state.recent.filter((x) => x !== q)].slice(0, 8);
  savePrefs(); renderRecent();
}

// ------------------------------------------------------------------ nav
function bindNav() {
  $$(".nav-item").forEach((b) => (b.onclick = () => {
    showView(b.dataset.view);
    $("#sidebar").classList.remove("open"); $("#scrim").hidden = true;
  }));
  $("#newChat").onclick = () => {
    showView("ask");
    $$(".turn", $("#thread")).forEach((t) => t.remove());
    $("#hero").hidden = false;
    $("#question").focus();
  };
}

function showView(view) {
  $$(".nav-item").forEach((b) => b.classList.toggle("active", b.dataset.view === view));
  $("#view-ask").hidden = view !== "ask";
  $("#view-library").hidden = view !== "library";
  $("#viewTitle").textContent = view === "ask" ? "Ask a question" : "Source library";
  $("#newChat").hidden = view !== "ask";
  if (view === "library") loadLibrary();
}

// ------------------------------------------------------------------ composer
function bindComposer() {
  const ta = $("#question");
  const grow = () => { ta.style.height = "auto"; ta.style.height = Math.min(ta.scrollHeight, 180) + "px"; };
  ta.addEventListener("input", grow);
  ta.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); $("#composer").requestSubmit(); }
  });
  $("#composer").addEventListener("submit", (e) => {
    e.preventDefault();
    const q = ta.value.trim();
    if (q.length < 3) { toast("Please type a longer question."); return; }
    ta.value = ""; grow();
    ask(q);
  });
}

function renderExamples() {
  $("#examples").innerHTML = EXAMPLES.map((ex) => `
    <button class="example" data-q="${esc(ex.q)}">
      <span class="ex-icon">${ICON[ex.icon]}</span>
      <span><span class="ex-tag">${esc(ex.tag)}</span><span class="ex-text">${esc(ex.q)}</span></span>
    </button>`).join("");
  $("#examples").onclick = (e) => { const b = e.target.closest("[data-q]"); if (b) ask(b.dataset.q); };
}

function setBusy(b) {
  state.busy = b;
  $("#send").disabled = b;
}

// ------------------------------------------------------------------ ask flow
async function ask(question) {
  if (state.busy) return;
  if (!state.ready) { toast("Index is still loading — try again in a few seconds."); return; }
  setBusy(true);
  pushRecent(question);
  $("#hero").hidden = true;
  const id = ++state.turn;
  const turn = document.createElement("article");
  turn.className = "turn";
  turn.id = `turn-${id}`;
  turn.innerHTML = `
    <div class="q-bubble"><div>${esc(question)}</div></div>
    <div class="r">
      <div class="thinking"><span class="dots"><i></i><i></i><i></i></span>
        Searching ${state.info ? fmt(state.info.index.vectors) + " " : ""}passages${state.rerank ? " and reranking" : ""}…</div>
    </div>`;
  $("#thread").appendChild(turn);
  turn.scrollIntoView({ behavior: "smooth", block: "start" });
  const r = $(".r", turn);

  let res;
  try {
    res = await api("/api/query", {
      query: question,
      filters: { ...state.filters },
      auto_filters: state.auto,
      rerank: state.rerank,
      top_k: state.topK,
    });
  } catch (e) {
    r.innerHTML = callout("danger", "warn", `<b>Search failed.</b> ${esc(e.message)}`);
    setBusy(false);
    return;
  }

  const terms = highlightTerms(question, res.entities);
  const wantLlm = state.llm && state.info?.llm?.available && res.evidence.length > 0;
  r.innerHTML = `
    ${renderMeta(res)}
    ${res.warnings.map((w) => callout("warn", "warn", esc(w))).join("")}
    <div class="answer-slot"></div>
    ${renderSources(res, id, terms)}`;
  bindSources(r, res, id, terms);

  const slot = $(".answer-slot", r);
  if (!res.evidence.length) {
    slot.innerHTML = callout("info", "info", "<b>No matching passages found.</b> Try rephrasing, removing filters, or using the crop's common name.");
  } else if (wantLlm) {
    slot.innerHTML = `<div class="answer-card">
      <div class="answer-head"><span class="ai">${ICON.spark} Writing a grounded answer</span><span class="dots"><i></i><i></i><i></i></span></div>
      <div class="shimmer"><div></div><div></div><div></div><div></div></div></div>`;
    try {
      const ans = await api("/api/answer", { query: question, chunk_ids: res.evidence.map((e) => e.chunk_id), language: state.lang });
      slot.innerHTML = renderAnswer(ans, res, id);
      bindAnswer(slot, id);
    } catch (e) {
      slot.innerHTML = callout("danger", "warn", `<b>Answer failed.</b> ${esc(e.message)} The source passages below are still valid.`);
    }
  } else if (state.llm && !state.info?.llm?.available) {
    slot.innerHTML = callout("info", "info",
      "Showing verified source passages only. Add <code>GEMINI_API_KEY</code> or <code>DEEPSEEK_API_KEY</code> to <code>.env</code> and restart the server to get an AI-written summary with citations.");
  }
  setBusy(false);
}

function callout(kind, icon, html) {
  return `<div class="callout ${kind}">${ICON[icon]}<div>${html}</div></div>`;
}

function renderMeta(res) {
  const tags = [];
  for (const [field, values] of Object.entries(res.entities || {})) {
    for (const v of values) tags.push(`<span class="tag green"><span class="k">${ENTITY_LABELS[field] || field}</span> <b>${esc(v)}</b></span>`);
  }
  const hasFilters = ["crops", "states", "seasons"].some((k) => res.applied_filters[k].length) || res.applied_filters.min_year;
  const lvl = {
    strict: ["green", "Exact filter match", "Every passage matches all of your crop / state / season filters."],
    soft: ["blue", "Filtered + general guidance", "Passages match your filters or are general guidance with no crop/state tag."],
    none: hasFilters ? ["amber", "Filters relaxed", "Too few passages matched the filters, so the whole library was searched."]
                     : ["", "Whole library", "No crop / state / season filters were applied."],
  }[res.filter_level] || ["", res.filter_level, ""];
  tags.push(`<span class="tag ${lvl[0]}" title="${esc(lvl[2])}">${ICON.filter} ${esc(lvl[1])}</span>`);
  const t = res.timings_ms || {};
  const tip = Object.entries(t).map(([k, v]) => `${k}: ${v} ms`).join("\n");
  return `<div class="meta-row">${tags.join("")}<span class="spacer"></span>
    <span class="tag" title="${esc(tip)}">${ICON.clock} ${Math.round(t.total || 0)} ms</span></div>`;
}

function highlightTerms(question, entities) {
  const words = question.toLowerCase().split(/[^\p{L}\p{M}\p{N}]+/u).filter((w) => w.length >= 4 && !STOP.has(w));
  const ents = Object.values(entities || {}).flat().map((s) => s.toLowerCase());
  return [...new Set([...ents, ...words])].sort((a, b) => b.length - a.length).slice(0, 20);
}

function highlight(text, terms) {
  const raw = String(text ?? "");
  if (!terms.length) return esc(raw);
  const re = new RegExp(`(?<![A-Za-z])(${terms.map(escRe).join("|")})`, "giu");
  let out = "", last = 0, m;
  while ((m = re.exec(raw)) !== null) {
    if (!m[0]) { re.lastIndex++; continue; }
    out += esc(raw.slice(last, m.index)) + `<mark>${esc(m[0])}</mark>`;
    last = m.index + m[0].length;
  }
  return out + esc(raw.slice(last));
}

const pagesLabel = (e) => e.page_start == null ? "" : e.page_start === e.page_end ? `p. ${e.page_start}` : `pp. ${e.page_start}–${e.page_end}`;

function renderSources(res, id, terms) {
  if (!res.evidence.length) return "";
  const useRerank = res.evidence.some((e) => e.rerank_score != null);
  const scores = res.evidence.map((e) => (useRerank ? e.rerank_score : e.fused_score));
  const max = Math.max(...scores), min = Math.min(...scores);
  const rel = (s) => useRerank ? 1 / (1 + Math.exp(-s)) : max > 0 ? (s / max) : 0;
  const cards = res.evidence.map((e, i) => {
    const pct = Math.max(6, Math.round(rel(scores[i]) * 100));
    const how = [e.dense_rank ? `Meaning #${e.dense_rank}` : "", e.sparse_rank ? `Keywords #${e.sparse_rank}` : ""].filter(Boolean).join(" · ");
    const crumb = (e.heading_path || []).filter((h) => !/^Page \d+$/.test(h)).join(" › ");
    const tags = [
      e.is_recommendation_block ? `<span class="tag green">Recommendation</span>` : "",
      e.contains_table ? `<span class="tag blue">Table</span>` : "",
      ...(e.crops || []).slice(0, 3).map((c) => `<span class="tag">${esc(cap(c))}</span>`),
    ].join("");
    return `
    <div class="source" id="src-${id}-${e.rank}" data-i="${i}">
      <div class="source-top">
        <div class="badge-n" title="Source ${e.rank}">S${e.rank}</div>
        <div class="source-main">
          <div class="source-title">${esc(e.title)}</div>
          <div class="source-sub">
            <span>${esc(prettyCollection(e.collection))}</span>
            ${e.publication_date ? `<span class="sep"></span><span>${esc(String(e.publication_date).slice(0, 4))}</span>` : ""}
            ${pagesLabel(e) ? `<span class="sep"></span><span>${pagesLabel(e)}</span>` : ""}
            ${e.publisher ? `<span class="sep"></span><span>${esc(e.publisher)}</span>` : ""}
          </div>
          ${crumb ? `<div class="crumb" title="${esc(crumb)}">${esc(crumb)}</div>` : ""}
        </div>
        <div class="score" title="${useRerank ? `Cross-encoder score ${e.rerank_score.toFixed(3)}` : `RRF score ${e.fused_score.toFixed(4)}`}\n${esc(how)}">
          ${useRerank ? "Relevance" : "Match"}<div class="meter"><i style="width:${pct}%"></i></div>
          <div style="margin-top:4px">${esc(how)}</div>
        </div>
      </div>
      <div class="snippet">${highlight(e.text, terms)}</div>
      <div class="source-actions">
        ${e.text.length > 420 ? `<button class="btn small" data-act="toggle">${ICON.expand}<span>Read more</span></button>` : ""}
        <button class="btn small" data-act="context">${ICON.layers}<span>Context</span></button>
        <button class="btn small" data-act="pages">${ICON.page}<span>Original page</span></button>
        <button class="btn small" data-act="copy" title="Copy citation">${ICON.copy}</button>
        <span class="tags">${tags}</span>
      </div>
    </div>`;
  }).join("");
  return `<div class="sources-head"><h4>Sources</h4><span>${res.evidence.length} passages · ranked by ${useRerank ? "cross-encoder" : "hybrid search (meaning + keywords)"}</span></div>
          <div class="sources">${cards}</div>`;
}

function bindSources(root, res, id, terms) {
  $$(".source", root).forEach((card) => {
    const e = res.evidence[+card.dataset.i];
    card.addEventListener("click", async (ev) => {
      const b = ev.target.closest("[data-act]"); if (!b) return;
      const act = b.dataset.act;
      if (act === "toggle") {
        const sn = $(".snippet", card), open = sn.classList.toggle("open");
        b.innerHTML = `${open ? ICON.collapse : ICON.expand}<span>${open ? "Show less" : "Read more"}</span>`;
      } else if (act === "context") openChunk(e, terms, "context");
      else if (act === "pages") openChunk(e, terms, "pages");
      else if (act === "copy") {
        const cite = `${e.title}${e.publication_date ? ` (${String(e.publication_date).slice(0, 4)})` : ""}, ${prettyCollection(e.collection)}${pagesLabel(e) ? `, ${pagesLabel(e)}` : ""}. "${e.text.slice(0, 200)}…"`;
        try { await navigator.clipboard.writeText(cite); toast("Citation copied"); } catch { toast("Copy failed"); }
      }
    });
  });
}

// ------------------------------------------------------------------ answer rendering
function renderAnswer(ans, res, id) {
  if (ans.status === "unavailable") return callout("info", "info", esc(ans.message));
  if (ans.status === "error") return callout("danger", "warn", `<b>The AI summary failed.</b> ${esc(ans.message)}<br>The source passages below are still valid.`);
  if (ans.status === "insufficient_evidence") {
    return callout("warn", "warn", `<b>Not enough evidence.</b> The retrieved passages don't answer this question directly, so no summary was written. Review the sources below, or rephrase with more detail (crop, stage, symptom).`);
  }
  const n = res.evidence.length;
  const warnings = [];
  if (ans.unverified_quantities?.length) {
    warnings.push(callout("danger", "warn",
      `<b>Check these numbers:</b> ${ans.unverified_quantities.map((q) => `<code>${esc(q)}</code>`).join(" ")} — they do not appear in any cited passage. Do not apply doses that you cannot find in the sources.`));
  }
  if (ans.unverified_chemicals?.length) {
    warnings.push(callout("danger", "warn",
      `<b>Unverified pesticide(s):</b> ${ans.unverified_chemicals.map((c) => `<code>${esc(c)}</code>`).join(" ")} — not found in the cited passages. Confirm with your local KVK before use.`));
  }
  if (ans.invalid_citations?.length) {
    warnings.push(callout("warn", "warn", `The answer cites sources that don't exist (${ans.invalid_citations.map((x) => "S" + x).join(", ")}). Treat those sentences with caution.`));
  }
  const cited = ans.cited_sources?.length || 0;
  const flags = (ans.unverified_quantities?.length || 0) + (ans.unverified_chemicals?.length || 0);
  return `<div class="answer-card">
    <div class="answer-head">
      <span class="ai">${ICON.spark} Answer from the sources</span>
      <span class="right">
        <span class="tag ${cited ? "green" : "amber"}">${cited}/${n} sources cited</span>
        ${flags ? `<span class="tag red">${flags} item(s) to check</span>` : `<span class="tag green">Verified against sources</span>`}
      </span>
    </div>
    ${warnings.join("")}
    <div class="md">${renderMarkdown(ans.text, n)}</div>
    <div class="answer-foot">
      <span>${esc(ans.provider)} · ${esc(ans.model || "")}</span><span>·</span><span>${fmt(Math.round(ans.latency_ms))} ms</span>
      <span class="spacer"></span>
      <button class="btn small" data-act="copy-answer">${ICON.copy}<span>Copy</span></button>
    </div>
    <textarea hidden class="raw">${esc(ans.text)}</textarea>
  </div>`;
}

function bindAnswer(slot, id) {
  slot.addEventListener("click", async (e) => {
    const c = e.target.closest(".cite");
    if (c) {
      const el = document.getElementById(`src-${id}-${c.dataset.s}`);
      if (el) { el.scrollIntoView({ behavior: "smooth", block: "center" }); el.classList.remove("flash"); void el.offsetWidth; el.classList.add("flash"); }
      return;
    }
    if (e.target.closest('[data-act="copy-answer"]')) {
      try { await navigator.clipboard.writeText($(".raw", slot).value); toast("Answer copied"); } catch { toast("Copy failed"); }
    }
  });
}

function renderMarkdown(md, nSources) {
  const inline = (t) => {
    let s = esc(t);
    s = s.replace(/`([^`]+)`/g, "<code>$1</code>");
    s = s.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
    s = s.replace(/(^|[^*\w])\*(?!\s)([^*]+?)\*(?!\w)/g, "$1<em>$2</em>");
    // [S1, S2] / [S1; S3] -> [S1][S2]
    s = s.replace(/\[(S\d+(?:\s*[,;]\s*S\d+)+)\]/g, (_, g) => g.split(/[,;]/).map((x) => `[${x.trim()}]`).join(""));
    s = s.replace(/\[S(\d+)\]/g, (_, d) => `<button type="button" class="cite${+d > nSources || +d < 1 ? " bad" : ""}" data-s="${d}" title="Go to source S${d}">${d}</button>`);
    return s;
  };
  const lines = String(md || "").replace(/\r/g, "").split("\n");
  let html = "", list = null, para = [];
  const flushPara = () => { if (para.length) { html += `<p>${inline(para.join(" "))}</p>`; para = []; } };
  const closeList = () => { if (list) { html += `</${list}>`; list = null; } };
  for (const raw of lines) {
    const line = raw.trim();
    let m;
    if (!line) { flushPara(); closeList(); continue; }
    if ((m = line.match(/^#{1,6}\s+(.*)$/))) { flushPara(); closeList(); html += `<h4>${inline(m[1].replace(/\*\*/g, ""))}</h4>`; continue; }
    if ((m = line.match(/^[-*•]\s+(.*)$/))) { flushPara(); if (list !== "ul") { closeList(); html += "<ul>"; list = "ul"; } html += `<li>${inline(m[1])}</li>`; continue; }
    if ((m = line.match(/^\d+[.)]\s+(.*)$/))) { flushPara(); if (list !== "ol") { closeList(); html += "<ol>"; list = "ol"; } html += `<li>${inline(m[1])}</li>`; continue; }
    if (/^(-{3,}|\*{3,})$/.test(line)) { flushPara(); closeList(); continue; }
    closeList(); para.push(line);
  }
  flushPara(); closeList();
  return html;
}

// ------------------------------------------------------------------ drawer (reader)
const drawerState = { tabs: [], active: null, onClose: null };

function bindDrawer() {
  $("#closeDrawer").onclick = closeDrawer;
  $("#drawerScrim").onclick = closeDrawer;
  document.addEventListener("keydown", (e) => { if (e.key === "Escape" && $("#drawer").classList.contains("open")) closeDrawer(); });
  $("#drawerTabs").addEventListener("click", (e) => { const b = e.target.closest("button[data-tab]"); if (b) activateTab(b.dataset.tab); });
}

function openDrawer({ kicker, title, tabs, initial }) {
  $("#drawerKicker").textContent = kicker || "";
  $("#drawerTitle").textContent = title || "";
  drawerState.tabs = tabs;
  $("#drawerTabs").innerHTML = tabs.length > 1 ? tabs.map((t) => `<button data-tab="${t.id}">${esc(t.label)}</button>`).join("") : "";
  const d = $("#drawer");
  d.classList.add("open"); d.setAttribute("aria-hidden", "false");
  $("#drawerScrim").hidden = false;
  activateTab(initial || tabs[0].id);
  setTimeout(() => $("#closeDrawer").focus(), 50);
}

function closeDrawer() {
  const d = $("#drawer");
  d.classList.remove("open"); d.setAttribute("aria-hidden", "true");
  $("#drawerScrim").hidden = true;
}

function activateTab(tabId) {
  const tab = drawerState.tabs.find((t) => t.id === tabId); if (!tab) return;
  drawerState.active = tabId;
  $$("#drawerTabs button").forEach((b) => b.classList.toggle("on", b.dataset.tab === tabId));
  const body = $("#drawerBody"), foot = $("#drawerFoot");
  body.scrollTop = 0;
  foot.innerHTML = "";
  body.innerHTML = `<div class="shimmer"><div></div><div></div><div></div><div></div></div>`;
  Promise.resolve(tab.render(body, foot)).catch((e) => { body.innerHTML = callout("danger", "warn", esc(e.message)); });
}

function openChunk(e, terms, initial) {
  const kicker = [prettyCollection(e.collection), pagesLabel(e), e.publication_date ? String(e.publication_date).slice(0, 4) : ""].filter(Boolean).join(" · ");
  let chunkPromise = null;
  const getChunk = () => (chunkPromise ??= api(`/api/chunks/${e.chunk_id}`));
  openDrawer({
    kicker, title: e.title, initial,
    tabs: [
      { id: "passage", label: "Passage", render: (body) => {
        const crumb = (e.heading_path || []).join(" › ");
        body.innerHTML = `${crumb ? `<div class="page-label">${esc(crumb)}</div>` : ""}<div class="reader">${highlight(e.text, terms)}</div>`;
      } },
      { id: "context", label: "Surrounding section", render: async (body) => {
        const c = await getChunk();
        if (!c.parent_text) { body.innerHTML = `<div class="reader">${highlight(e.text, terms)}</div>`; return; }
        body.innerHTML = `<div class="page-label">Full section containing this passage</div><div class="reader">${markPassage(c.parent_text, e.text, terms)}</div>`;
        $(".hl", body)?.scrollIntoView({ block: "center" });
      } },
      { id: "pages", label: "Original page", render: (body, foot) => renderPages(body, foot, e.document_id, e.page_start || 1, e.page_end || e.page_start || 1, e.text, terms) },
      { id: "details", label: "Details", render: (body) => {
        body.innerHTML = `<dl class="kv">
          <dt>Document</dt><dd>${esc(e.title)}</dd>
          <dt>Collection</dt><dd>${esc(prettyCollection(e.collection))}</dd>
          <dt>Publisher</dt><dd>${esc(e.publisher || "–")}</dd>
          <dt>Published</dt><dd>${esc(e.publication_date || "–")}</dd>
          <dt>Pages</dt><dd>${esc(pagesLabel(e) || "–")}</dd>
          <dt>Source file</dt><dd><code>${esc(e.source_uri)}</code></dd>
          <dt>Chunk id</dt><dd>${e.chunk_id} (parent ${e.parent_id ?? "–"})</dd>
          <dt>Ranking</dt><dd>Meaning #${e.dense_rank ?? "–"} · Keywords #${e.sparse_rank ?? "–"} · RRF ${e.fused_score.toFixed(4)}${e.rerank_score != null ? ` · reranker ${e.rerank_score.toFixed(3)}` : ""}</dd>
          <dt>Tags</dt><dd>${[...(e.crops || []), ...(e.states || []), ...(e.seasons || [])].map(esc).join(", ") || "–"}</dd>
        </dl>`;
      } },
    ],
  });
}

/** Wrap the passage inside a larger text in a highlighted block (best effort, whitespace-insensitive). */
function locate(hay, needle) {
  const words = needle.split(/\s+/).filter(Boolean);
  if (words.length < 6) return null;
  const mk = (ws) => new RegExp(ws.map(escRe).join("\\s+"));
  const n = Math.min(8, Math.floor(words.length / 2));
  const head = mk(words.slice(0, n)).exec(hay);
  const tailRe = mk(words.slice(-n));
  if (head) {
    const rest = hay.slice(head.index);
    const tail = tailRe.exec(rest);
    return [head.index, tail ? head.index + tail.index + tail[0].length : Math.min(hay.length, head.index + needle.length)];
  }
  const tail = tailRe.exec(hay);
  return tail ? [0, tail.index + tail[0].length] : null;
}

function markPassage(hay, needle, terms) {
  const span = locate(hay, needle);
  if (!span) return highlight(hay, terms);
  const [a, b] = span;
  return `${highlight(hay.slice(0, a), terms)}<span class="hl">${highlight(hay.slice(a, b), terms)}</span>${highlight(hay.slice(b), terms)}`;
}

async function renderPages(body, foot, docId, start, end, passage, terms) {
  end = Math.min(end, start + 4);
  const data = await api(`/api/documents/${docId}/pages?start=${start}&end=${end}`);
  if (!data.pages.length) {
    body.innerHTML = `<div class="empty-state">${ICON.page}<div>Page ${start} was not found in the original file.</div></div>`;
  } else {
    body.innerHTML = data.pages.map((p) => `
      <div class="page-label">${p.page != null ? `Page ${p.page}` : "Document"}</div>
      <div class="reader">${passage ? markPassage(p.text, passage, terms) : highlight(p.text, terms || [])}</div>`).join("");
    $(".hl", body)?.scrollIntoView({ block: "center" });
  }
  if (data.total_pages) {
    const span = end - start;
    foot.innerHTML = `
      <button class="btn small" data-nav="prev" ${start <= 1 ? "disabled" : ""}>${ICON.left}<span>Previous</span></button>
      <span class="spacer"></span><span>${start === end ? `Page ${start}` : `Pages ${start}–${end}`} of ${data.total_pages}</span><span class="spacer"></span>
      <button class="btn small" data-nav="next" ${end >= data.total_pages ? "disabled" : ""}><span>Next</span>${ICON.right}</button>`;
    foot.onclick = (ev) => {
      const b = ev.target.closest("[data-nav]"); if (!b || b.disabled) return;
      const s = b.dataset.nav === "next" ? end + 1 : Math.max(1, start - span - 1);
      body.innerHTML = `<div class="shimmer"><div></div><div></div><div></div></div>`;
      body.scrollTop = 0;
      renderPages(body, foot, docId, s, s + span, passage, terms).catch((e) => (body.innerHTML = callout("danger", "warn", esc(e.message))));
    };
  }
}

// ------------------------------------------------------------------ library
async function loadLibrary() {
  if (!state.docs) {
    $("#docGrid").innerHTML = `<div class="shimmer"><div></div><div></div><div></div></div>`;
    try { state.docs = await api("/api/documents"); }
    catch (e) { $("#docGrid").innerHTML = callout("danger", "warn", esc(e.message)); return; }
    const colls = [...new Set(state.docs.map((d) => d.collection))];
    $("#libCollections").innerHTML = [`<button class="pill on" data-c="all">All</button>`,
      ...colls.map((c) => `<button class="pill" data-c="${esc(c)}">${esc(prettyCollection(c))}</button>`)].join("");
    $("#libCollections").onclick = (e) => {
      const b = e.target.closest("[data-c]"); if (!b) return;
      state.libCollection = b.dataset.c;
      $$("#libCollections .pill").forEach((p) => p.classList.toggle("on", p === b));
      renderLibrary();
    };
    $("#libSearch").oninput = renderLibrary;
    $("#docGrid").onclick = (e) => {
      const b = e.target.closest("[data-doc]"); if (!b) return;
      openDocument(state.docs.find((d) => d.id === +b.dataset.doc));
    };
  }
  renderLibrary();
}

function renderLibrary() {
  const q = $("#libSearch").value.trim().toLowerCase();
  const docs = state.docs.filter((d) =>
    (state.libCollection === "all" || d.collection === state.libCollection) &&
    (!q || `${d.title} ${d.source_uri}`.toLowerCase().includes(q)));
  const chunks = docs.reduce((a, d) => a + d.chunks, 0);
  $("#libSummary").textContent = `${docs.length} document${docs.length === 1 ? "" : "s"} · ${fmt(chunks)} searchable passages`;
  $("#docGrid").innerHTML = docs.length ? docs.map((d) => `
    <button class="doc" data-doc="${d.id}">
      <div class="doc-kicker"><span>${esc(prettyCollection(d.collection))}</span><span>${esc(d.publication_date ? String(d.publication_date).slice(0, 4) : "")}</span></div>
      <div class="doc-title">${esc(d.title || d.source_uri)}</div>
      <div class="doc-meta"><span>${d.pages ? `${fmt(d.pages)} pages` : ""}</span><span>${fmt(d.chunks)} passages</span><span>${esc((d.language || "").toUpperCase())}</span></div>
    </button>`).join("")
    : `<div class="empty-state">${ICON.search}<div>No documents match “${esc(q)}”.</div></div>`;
}

function openDocument(d) {
  openDrawer({
    kicker: [prettyCollection(d.collection), d.publication_date ? String(d.publication_date).slice(0, 4) : ""].filter(Boolean).join(" · "),
    title: d.title || d.source_uri,
    tabs: [
      { id: "pages", label: "Read", render: (body, foot) => renderPages(body, foot, d.id, 1, 1, null, []) },
      { id: "details", label: "Details", render: (body) => {
        body.innerHTML = `<dl class="kv">
          <dt>Title</dt><dd>${esc(d.title || "–")}</dd>
          <dt>Collection</dt><dd>${esc(prettyCollection(d.collection))}</dd>
          <dt>Publisher</dt><dd>${esc(d.publisher || "–")}</dd>
          <dt>Published</dt><dd>${esc(d.publication_date || "–")}</dd>
          <dt>Language</dt><dd>${esc(d.language || "–")}</dd>
          <dt>Pages</dt><dd>${fmt(d.pages)}</dd>
          <dt>Passages</dt><dd>${fmt(d.chunks)}</dd>
          <dt>Source file</dt><dd><code>${esc(d.source_uri)}</code></dd>
        </dl>
        <button class="btn" id="askAboutDoc">${ICON.search}<span>Ask only within this collection</span></button>`;
        $("#askAboutDoc").onclick = () => {
          state.filters.collections = [d.collection];
          onFiltersChanged(); closeDrawer(); showView("ask"); $("#question").focus();
          toast(`Filtering to ${prettyCollection(d.collection)}`);
        };
      } },
    ],
  });
}
