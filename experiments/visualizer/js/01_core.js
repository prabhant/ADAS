/* 01_core.js — State, indexes, formatting, syntax highlighting, and export helpers. */

const DESIGNER_COLORS = {
  qwen30: "#2563eb",
  qwen35: "#0ea5e9",
  nano: "#10b981",
  oss20: "#f59e0b",
  oss120: "#ef4444",
  super: "#8b5cf6",
  qwen14: "#14b8a6",
  qwen27: "#d946ef",
  haiku: "#ec4899",
  luna: "#6366f1",
  random: "#64748b",
  gpt35: "#ea580c",
  custom: "#0284c7",
  seed: "#64748b",
};

const MOTIF_LABELS = {
  ensembling: "Ensembling",
  majority_voting: "Majority voting",
  critic_loop: "Critic / refine loop",
  role_specialization: "Role specialization",
  decomposition: "Task decomposition",
  routing: "Dynamic routing",
  verification: "Verification step",
  early_exit: "Conditional early exit",
};

const FLAG_LABELS = {
  parallel: "Parallel workers",
  iterative: "Iterative loop",
  routing: "Agent-routed",
  vote: "Python rank / vote",
  exec: "Code execution",
  answerFirst: "Answer-before-reasoning!",
  directTask: "Direct task fallback",
};

const S = {
  tab: "studio",
  experiment: "drop",
  metric: "test",
  selected: null,
  compareMode: false,
  compareWith: null,
  direction: "auto",
  useRuntime: false,
  hiddenDesigners: new Set(),
  studioFilter: "all",
  studioCell: "all",
  studioSort: "gen",
  studioQuery: "",
  studioAllExps: false,
  selectedNodeId: null,
  landscapeX: "calls",
  landscapeFocus: true,
  lineageCell: null,
  lineageMode: "struct",
  lineageColor: "score",
  mapLayout: "force",
  mapColor: "designer",
};

const designById = new Map();
const cellById = new Map();
const expById = new Map();
const designerById = new Map();
const designsByExp = new Map();
const designsByCell = new Map();
const childrenOf = new Map();
const runtimeGraphsByDesign = new Map();

function rebuildIndexes() {
  designById.clear();
  cellById.clear();
  expById.clear();
  designerById.clear();
  designsByExp.clear();
  designsByCell.clear();
  childrenOf.clear();

  for (const dm of ATLAS.designers) designerById.set(dm.id, dm);
  if (!designerById.has("custom")) {
    designerById.set("custom", { id: "custom", name: "Custom / Imported", short: "Custom", family: "Custom" });
  }
  for (const ex of ATLAS.experiments) {
    expById.set(ex.id, ex);
    designsByExp.set(ex.id, []);
  }
  for (const c of ATLAS.cells) {
    cellById.set(c.cell, c);
    designsByCell.set(c.cell, []);
  }
  for (const d of ATLAS.designs) {
    designById.set(d.id, d);
    if (!designsByExp.has(d.experiment)) designsByExp.set(d.experiment, []);
    designsByExp.get(d.experiment).push(d);
    if (!designsByCell.has(d.cell)) designsByCell.set(d.cell, []);
    designsByCell.get(d.cell).push(d);
  }
  for (const d of ATLAS.designs) {
    if (d.parent) {
      if (!childrenOf.has(d.parent)) childrenOf.set(d.parent, []);
      childrenOf.get(d.parent).push(d);
    }
  }
}

function esc(str) {
  return String(str == null ? "" : str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function trunc(str, max = 36) {
  const s = String(str == null ? "" : str);
  return s.length <= max ? s : s.slice(0, max - 1) + "…";
}

function fmtPct(v) {
  return v == null || Number.isNaN(v) ? "–" : Number(v).toFixed(1) + "%";
}

function fmtPP(v) {
  if (v == null || Number.isNaN(v)) return "–";
  const n = Number(v);
  return (n >= 0 ? "+" : "") + n.toFixed(1) + " pp";
}

function fmtNum(v) {
  if (v == null || Number.isNaN(v)) return "–";
  const n = Number(v);
  return Number.isInteger(n) ? n.toLocaleString() : n.toFixed(2);
}

function designerColor(key) {
  return DESIGNER_COLORS[key] || "#0284c7";
}

function designerName(key) {
  const m = designerById.get(key);
  return m ? m.short || m.name : key;
}

function expInfo(expId = S.experiment) {
  return expById.get(expId) || ATLAS.experiments[0];
}

function metricOf(d) {
  if (!d) return null;
  if (S.metric === "test") return d.test != null ? d.test : null;
  return d.validation != null ? d.validation : null;
}

function scoreOrFallback(d) {
  if (!d) return null;
  if (S.metric === "test") return d.test != null ? d.test : d.validation;
  return d.validation != null ? d.validation : d.test;
}

function metricLabel(expId = S.experiment) {
  const ex = expInfo(expId);
  const kind = ex && ex.metric === "F1" ? "F1" : "accuracy";
  return `${S.metric === "test" ? "Test" : "Validation"} ${kind} (%)`;
}

function getGraph(d, preferRuntime = false) {
  if (!d) return null;
  if (preferRuntime && runtimeGraphsByDesign.has(d.id)) {
    return runtimeGraphsByDesign.get(d.id);
  }
  return ATLAS.graphs[d.hash] || null;
}

function getCodeEntry(d) {
  if (!d) return { code: "", thought: "" };
  return CODE_STORE[d.hash] || { code: "", thought: "" };
}

function visibleDesignsInExp(expId = S.experiment) {
  return (designsByExp.get(expId) || []).filter(d => d.seed || !S.hiddenDesigners.has(d.designer));
}

function defaultDesignForExp(expId) {
  const list = designsByExp.get(expId) || [];
  const winners = list.filter(d => d.selected);
  if (winners.length) {
    winners.sort((a, b) => (scoreOrFallback(b) || 0) - (scoreOrFallback(a) || 0));
    return winners[0].id;
  }
  return list.length ? list[list.length - 1].id : null;
}

/* Python syntax highlighter with line numbers and synchronized line-highlighting */
const PY_KW = new Set("False None True and as assert async await break class continue def del elif else except finally for from global if import in is lambda nonlocal not or pass raise return try while with yield".split(" "));
const PY_BI = new Set("len range enumerate zip list dict set str int float bool sum max min sorted any all print isinstance getattr hasattr round abs map filter reversed tuple type super self Counter defaultdict".split(" "));

function highlightPythonLine(line) {
  const re = /("""[\s\S]*?"""|'''[\s\S]*?'''|[rbfu]{0,2}"(?:\\.|[^"\\])*"|[rbfu]{0,2}'(?:\\.|[^'\\])*')|(#.*$)|(\b\d+(?:\.\d+)?\b)|(\b[A-Za-z_]\w*\b)|([\s\S])/g;
  let out = "", m, prev = "";
  while ((m = re.exec(line))) {
    if (m[1]) out += `<span class="st">${esc(m[1])}</span>`;
    else if (m[2]) out += `<span class="cm">${esc(m[2])}</span>`;
    else if (m[3]) out += `<span class="nu">${m[3]}</span>`;
    else if (m[4]) {
      const w = m[4];
      if (w === "LLMAgentBase" || w === "Info") out += `<span class="ag">${w}</span>`;
      else if (PY_KW.has(w)) out += `<span class="kw">${w}</span>`;
      else if (prev === "def" || prev === "class") out += `<span class="fn">${w}</span>`;
      else if (PY_BI.has(w)) out += `<span class="bi">${w}</span>`;
      else out += w;
      prev = w;
      continue;
    } else {
      out += esc(m[5]);
    }
    if (m[5] && !/\s/.test(m[5])) prev = m[5];
  }
  return out;
}

function renderCodeBlock(container, code, highlightLines = []) {
  const hlSet = new Set(highlightLines || []);
  const lines = String(code || "").split("\n");
  container.innerHTML = lines.map((line, i) => {
    const ln = i + 1;
    const isHl = hlSet.has(ln);
    return `<span class="code-line${isHl ? " hl" : ""}" data-ln="${ln}"><span class="code-ln">${ln}</span>${highlightPythonLine(line)}</span>`;
  }).join("");
  if (highlightLines && highlightLines.length) {
    const first = container.querySelector(`.code-line[data-ln="${highlightLines[0]}"]`);
    if (first) {
      container.scrollTop = Math.max(0, first.offsetTop - container.offsetTop - Math.round(container.clientHeight * 0.35));
    }
  }
}

function renderMarkdownLite(text) {
  if (!text) return `<span class="muted">No rationale recorded.</span>`;
  return esc(text)
    .replace(/\*\*(.+?)\*\*/g, "<b>$1</b>")
    .replace(/`([^`\n]+)`/g, "<code>$1</code>")
    .replace(/\n/g, "<br>");
}

/* Tooltip helpers */
const tipEl = document.getElementById("tooltip");
function showTip(ev, htmlContent) {
  tipEl.innerHTML = htmlContent;
  tipEl.classList.remove("hidden");
  moveTip(ev);
}
function moveTip(ev) {
  const pad = 14;
  const w = tipEl.offsetWidth || 240;
  const h = tipEl.offsetHeight || 80;
  let x = ev.clientX + pad;
  let y = ev.clientY + pad;
  if (x + w > window.innerWidth - 10) x = ev.clientX - w - pad;
  if (y + h > window.innerHeight - 10) y = ev.clientY - h - pad;
  tipEl.style.left = Math.max(8, x) + "px";
  tipEl.style.top = Math.max(8, y) + "px";
}
function hideTip() {
  tipEl.classList.add("hidden");
}

function segControl(container, options, activeVal, onChange) {
  const el = d3.select(container);
  el.classed("seg", true);
  el.selectAll("button").data(options, o => o.value).join("button")
    .text(o => o.label)
    .classed("on", o => o.value === activeVal)
    .on("click", (ev, o) => {
      if (o.value !== activeVal) onChange(o.value);
    });
}

function downloadBlob(content, filename, mime) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function exportSvgElement(svgNode, filename) {
  const clone = svgNode.cloneNode(true);
  clone.setAttribute("xmlns", "http://www.w3.org/2000/svg");
  const bg = getComputedStyle(document.documentElement).getPropertyValue("--canvas-bg").trim() || "#ffffff";
  const rect = document.createElementNS("http://www.w3.org/2000/svg", "rect");
  rect.setAttribute("width", "100%");
  rect.setAttribute("height", "100%");
  rect.setAttribute("fill", bg);
  clone.insertBefore(rect, clone.firstChild);
  const xml = '<?xml version="1.0" encoding="UTF-8"?>\n' + new XMLSerializer().serializeToString(clone);
  downloadBlob(xml, filename, "image/svg+xml;charset=utf-8");
}

function exportDesignJson(d) {
  const c = getCodeEntry(d);
  const payload = Object.assign({}, d, {
    graph: getGraph(d),
    runtimeGraph: runtimeGraphsByDesign.get(d.id) || null,
    code: c.code,
    thought: c.thought,
  });
  const slug = String(d.name || d.id).toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");
  downloadBlob(JSON.stringify(payload, null, 2), `${slug || "adas-design"}.json`, "application/json");
}

function updateUrlHash() {
  const params = new URLSearchParams();
  params.set("tab", S.tab);
  params.set("exp", S.experiment);
  if (S.selected) params.set("design", S.selected);
  history.replaceState(null, "", "#" + params.toString());
}
