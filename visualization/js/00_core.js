// ---- Core: data, helpers, sources, tooltips, tables ---------------------------------
const DATA = JSON.parse(document.getElementById("embedded-data").textContent);
const $ = selector => document.querySelector(selector);
const $$ = selector => Array.from(document.querySelectorAll(selector));
const SC = "Self-Consistency with Chain-of-Thought";
const DEBATE = "LLM Debate";
const QD = "Quality-Diversity";
const COT = "Chain-of-Thought";
const SHORT_REF = {[SC]: "Self-Consistency", [DEBATE]: "LLM Debate", [QD]: "Quality-Diversity", [COT]: "Chain-of-Thought", "Self-Refine (Reflexion)": "Self-Refine"};
const DESIGNER = Object.fromEntries(DATA.designers.map(d => [d.id, d]));
DESIGNER.seed = {id: "seed", name: "Hand-designed seed", short: "Seed"};
const EXPERIMENT = Object.fromEntries(DATA.experiments.map(e => [e.id, e]));
const VLLM = ["mmlu", "mgsm", "drop", "arc"];
const state = {
  view: "overview", overviewRef: "strongest", panel: "mmlu", panelRef: null, panelSelected: null,
  atlasExp: "arc", atlasDesigner: "all", atlasY: "test", atlasTrait: "any", atlasSeeds: true, atlasQuery: "", atlasDesign: null,
  lunaRef: "vsFormat", arcMode: "cot", originalSelection: "validation", domain: "mgsm", archiveMetric: "test",
  agent: null, agentQuery: "", transferMode: "delta"
};
const fmt = d3.format(".1f");
const signed = value => value == null ? "–" : Math.abs(value) < 0.05 ? "0.0" : d3.format("+.1f")(value);
const pct = value => value == null ? "–" : `${fmt(value)}%`;
const interval = value => value ? `${signed(value.estimate)} [${signed(value.low)}, ${signed(value.high)}]` : "–";
const color = key => getComputedStyle(document.documentElement).getPropertyValue(`--cp-${key}`).trim();
// A bound that rounds to 0.0 counts as touching zero, as in the written tables.
const above = value => !!value && value.low >= 0.05;
const below = value => !!value && value.high <= -0.05;
const verdict = value => !value ? "none" : above(value) ? "better" : below(value) ? "worse" : "same";
const verdictColor = value => ({better: "var(--cp-success)", worse: "var(--cp-danger)", same: "var(--cp-accent)", none: "var(--cp-border-strong)"})[verdict(value)];
const tooltip = $("#tooltip");
let lastSourceTrigger = null;
let uid = 0;

function el(tag, text, className) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  if (className) node.className = className;
  return node;
}
function clear(node) { node.replaceChildren(); return node; }
function refRange(name) {
  const parts = name.split(".");
  let value = DATA.refs;
  for (const part of parts) value = value?.[part];
  return value;
}
function refFile(name) {
  if (name.startsWith("copilot.")) return "findings_copilot.md";
  if (name.startsWith("xover.")) return "findings_copilot_crossover.md";
  if (name.startsWith("assess.")) return "study_assessment_2026-11-26.md";
  if (name.startsWith("xplan.")) return "experimental_plan_copilot_crossover.md";
  if (name === "crossoverLog") return "RUNLOG.md";
  if (["dropPanel", "dropSetup", "batch15", "workerFree", "fidelity", "mgsmFinal"].includes(name)) return "RUNLOG.md";
  if (name === "lunaPlan") return "experimental_plan_copilot.md";
  if (name.startsWith("questions.")) return "questions.md";
  return "findings.md";
}
function sourceButton(parent, ref, label) {
  const button = el("button", label, "source");
  button.dataset.ref = ref;
  parent.append(button);
  return button;
}
function fileButton(parent, file, start, end, label) {
  const button = el("button", label || `${file}:${start}-${end}`, "source");
  button.dataset.source = file;
  button.dataset.start = start;
  button.dataset.end = end;
  parent.append(button);
  return button;
}
function showSource(file, start = 1, end = start) {
  const source = DATA.sources[file];
  if (!source) throw new Error(`Unknown embedded source: ${file}`);
  lastSourceTrigger = document.activeElement;
  $("#source-title").textContent = file;
  $("#source-range").textContent = `Lines ${start}–${end} · scroll to read the whole document`;
  $("#source-hash").textContent = `SHA-256 ${source.sha256}`;
  const content = clear($("#source-content"));
  const fragment = document.createDocumentFragment();
  source.text.split("\n").forEach((line, index) => {
    const number = index + 1;
    const row = el("div", null, `source-line${number >= start && number <= end ? " highlighted" : ""}`);
    row.append(el("span", String(number), "line-no"), el("mark", line || " "));
    fragment.append(row);
  });
  content.append(fragment);
  $("#source-dialog").showModal();
  const highlighted = content.querySelector(".highlighted");
  content.scrollTop = highlighted ? Math.max(0, highlighted.offsetTop - content.offsetTop - 32) : 0;
}
document.addEventListener("click", event => {
  const refButton = event.target.closest("[data-ref]");
  if (refButton && refButton.classList.contains("source")) {
    const range = refRange(refButton.dataset.ref);
    if (range) showSource(refFile(refButton.dataset.ref), range[0], range[1] || range[0]);
    return;
  }
  const button = event.target.closest("[data-source]");
  if (button) showSource(button.dataset.source, Number(button.dataset.start || 1), Number(button.dataset.end || button.dataset.start || 1));
});
$("#close-source").addEventListener("click", () => $("#source-dialog").close());
$("#source-dialog").addEventListener("close", () => lastSourceTrigger?.focus());

function tip(event, text) {
  tooltip.textContent = text;
  tooltip.hidden = false;
  const rect = event.currentTarget.getBoundingClientRect();
  const x = event.clientX || rect.x + rect.width / 2;
  const y = event.clientY || rect.y;
  tooltip.style.left = `${Math.max(8, Math.min(x + 14, innerWidth - tooltip.offsetWidth - 12))}px`;
  tooltip.style.top = `${Math.max(8, Math.min(y + 14, innerHeight - tooltip.offsetHeight - 12))}px`;
}
function hideTip() { tooltip.hidden = true; }
function interactive(selection, describe, activate) {
  selection.attr("tabindex", 0).attr("role", activate ? "button" : "img")
    .attr("aria-label", d => describe(d).replace(/\n/g, ". "))
    .on("pointerenter", (event, d) => tip(event, describe(d)))
    .on("pointermove", (event, d) => tip(event, describe(d)))
    .on("pointerleave", hideTip).on("focus", (event, d) => tip(event, describe(d)))
    .on("blur", hideTip);
  if (activate) selection.classed("clickable", true)
    .on("click", (event, d) => { hideTip(); activate(d); })
    .on("keydown", (event, d) => {
      if (event.key === "Enter" || event.key === " ") { event.preventDefault(); hideTip(); activate(d); }
    });
}
function chart(target, height, minWidth = 0) {
  const host = typeof target === "string" ? $(target) : target;
  const width = Math.max(host.clientWidth, minWidth, 260);
  d3.select(host).selectAll("*").remove();
  const svg = d3.select(host).append("svg")
    .attr("viewBox", `0 0 ${width} ${height}`).attr("width", width).attr("height", height)
    .attr("role", "img").attr("aria-label", host.getAttribute("aria-label") || (host.id || "chart").replaceAll("-", " "));
  if (minWidth) svg.style("min-width", `${minWidth}px`);
  return {svg, width, height};
}
function bottomAxis(svg, scale, y, ticks = 5, formatter) {
  const axis = d3.axisBottom(scale).ticks(ticks).tickSize(4).tickPadding(7);
  if (formatter) axis.tickFormat(formatter);
  svg.append("g").attr("class", "axis").attr("transform", `translate(0,${y})`).call(axis);
}
function leftAxis(svg, scale, x, ticks = 5, formatter) {
  const axis = d3.axisLeft(scale).ticks(ticks).tickSize(0).tickPadding(7);
  if (formatter) axis.tickFormat(formatter);
  svg.append("g").attr("class", "axis").attr("transform", `translate(${x},0)`).call(axis);
}
function xGrid(svg, scale, bottom, top, ticks = 5) {
  svg.append("g").attr("class", "grid").attr("transform", `translate(0,${bottom})`)
    .call(d3.axisBottom(scale).ticks(ticks).tickSize(top - bottom).tickFormat(""));
}
function yGrid(svg, scale, left, right, ticks = 5) {
  svg.append("g").attr("class", "grid").attr("transform", `translate(${left},0)`)
    .call(d3.axisLeft(scale).ticks(ticks).tickSize(left - right).tickFormat(""));
}
function text(svg, x, y, value, cls = "chart-label", anchor = "start") {
  return svg.append("text").attr("x", x).attr("y", y).attr("class", cls).attr("text-anchor", anchor).text(value);
}
function makeTable(container, headers, rows, options = {}) {
  const host = clear(typeof container === "string" ? $(container) : container);
  const table = el("table");
  if (options.caption) table.append(el("caption", options.caption));
  const head = el("thead"), headRow = el("tr");
  headers.forEach(header => { const th = el("th", header); th.scope = "col"; headRow.append(th); });
  head.append(headRow);
  table.append(head);
  const body = el("tbody");
  rows.forEach((row, index) => {
    const tr = el("tr");
    if (options.rowId) tr.dataset.id = options.rowId(index);
    if (options.selected && options.selected(index)) tr.classList.add("selected");
    row.forEach((value, column) => {
      const cell = el(column === 0 ? "th" : "td");
      if (column === 0) { cell.scope = "row"; cell.style.background = "none"; cell.style.color = "var(--cp-text)"; cell.style.fontWeight = "500"; }
      else cell.className = "numeric";
      if (value instanceof Node) cell.append(value); else cell.textContent = value == null ? "–" : value;
      tr.append(cell);
    });
    if (options.activate) {
      tr.classList.add("data-row");
      tr.tabIndex = 0;
      tr.addEventListener("click", () => options.activate(index));
      tr.addEventListener("keydown", event => { if (event.key === "Enter") options.activate(index); });
    }
    body.append(tr);
  });
  table.append(body);
  host.append(table);
  return table;
}
function segmented(selector, attribute, current, onChange) {
  $$(`${selector} button`).forEach(button => {
    button.setAttribute("aria-pressed", String(button.dataset[attribute] === current));
    button.onclick = () => {
      $$(`${selector} button`).forEach(b => b.setAttribute("aria-pressed", String(b === button)));
      onChange(button.dataset[attribute]);
    };
  });
}
function wrapLines(textValue, maxChars, maxLines = 2) {
  const words = String(textValue).split(/\s+/);
  const lines = [];
  let line = "";
  for (const word of words) {
    if ((line + " " + word).trim().length > maxChars && line) {
      lines.push(line);
      line = word;
      if (lines.length === maxLines) break;
    } else line = (line + " " + word).trim();
  }
  if (lines.length < maxLines && line) lines.push(line);
  const used = lines.join(" ").length;
  if (used < String(textValue).length && lines.length) {
    let last = lines[lines.length - 1];
    if (last.length > maxChars - 1) last = last.slice(0, maxChars - 1);
    lines[lines.length - 1] = last.replace(/[\s,·/]+$/, "") + "…";
  }
  return lines;
}
// Forest plot shared by several views. rows: {label, sub, group, value, style, note, onClick}
function forest(target, rows, options = {}) {
  const rowH = options.rowHeight || 26;
  const groups = [...new Set(rows.map(r => r.group).filter(Boolean))];
  const left = options.left || 170, right = options.right || 132, top = 26;
  const height = top + rows.length * rowH + groups.length * 22 + 44;
  const {svg, width} = chart(target, height, options.minWidth || 520);
  const values = rows.filter(r => r.value).flatMap(r => [r.value.low, r.value.high]);
  let domain = options.domain || [Math.min(-3, d3.min(values) - 1), Math.max(3, d3.max(values) + 1)];
  const x = d3.scaleLinear().domain(domain).nice().range([left, width - right]);
  domain = x.domain();
  const bottom = height - 34;
  xGrid(svg, x, bottom, top - 6, 6);
  svg.append("line").attr("x1", x(0)).attr("x2", x(0)).attr("y1", top - 10).attr("y2", bottom).attr("stroke", "var(--cp-border-strong)").attr("stroke-dasharray", "4 4");
  text(svg, left, 12, options.leftLabel || "Worse than reference", "muted-label");
  text(svg, width - right, 12, options.rightLabel || "Better", "muted-label", "end");
  text(svg, width - 2, 12, options.valueHeader || "Δ [95% CI]", "muted-label", "end");
  let y = top;
  let currentGroup = null;
  rows.forEach(row => {
    if (row.group && row.group !== currentGroup) {
      currentGroup = row.group;
      y += 14;
      text(svg, 0, y, row.group.toUpperCase(), "group-label");
      if (row.groupNote) text(svg, width - 2, y, row.groupNote, "muted-label", "end");
      y += 8;
    }
    const yy = y + rowH / 2;
    const g = svg.append("g").datum(row);
    g.append("rect").attr("x", 0).attr("y", y + 1).attr("width", width).attr("height", rowH - 2).attr("rx", 6)
      .attr("fill", row.highlight ? "var(--cp-accent-soft)" : "transparent");
    text(g, left - 10, yy + 4, row.label, row.style === "control" ? "muted-label" : "chart-label", "end");
    const v = row.value;
    if (!v) {
      text(g, x(0) + 8, yy + 4, row.note || "Pending", "muted-label");
      text(g, width - 2, yy + 4, row.note || "Pending", "muted-label", "end");
    } else {
      const stroke = row.style === "control" ? "var(--cp-text-muted)" : verdictColor(v);
      if (v.high < domain[0]) {
        g.append("path").attr("d", `M${left + 8},${yy - 5}L${left},${yy}L${left + 8},${yy + 5}`).attr("fill", "none").attr("stroke", stroke).attr("stroke-width", 1.8);
        text(g, left + 14, yy + 4, "off scale", "muted-label");
      } else if (v.low > domain[1]) {
        g.append("path").attr("d", `M${width - right - 8},${yy - 5}L${width - right},${yy}L${width - right - 8},${yy + 5}`).attr("fill", "none").attr("stroke", stroke).attr("stroke-width", 1.8);
      } else {
        const lo = Math.max(domain[0], v.low), hi = Math.min(domain[1], v.high);
        if (v.low !== v.high) {
          g.append("line").attr("x1", x(lo)).attr("x2", x(hi)).attr("y1", yy).attr("y2", yy).attr("stroke", stroke).attr("stroke-width", 2);
          [lo, hi].forEach(e => g.append("line").attr("x1", x(e)).attr("x2", x(e)).attr("y1", yy - 4).attr("y2", yy + 4).attr("stroke", stroke));
        }
        const mid = Math.max(domain[0], Math.min(domain[1], v.estimate));
        if (row.style === "control") g.append("circle").attr("cx", x(mid)).attr("cy", yy).attr("r", 4.5).attr("fill", "var(--cp-surface)").attr("stroke", stroke).attr("stroke-width", 1.6);
        else g.append("circle").attr("cx", x(mid)).attr("cy", yy).attr("r", 5).attr("fill", stroke).attr("stroke", "var(--cp-surface)").attr("stroke-width", 1.5);
      }
      text(g, width - 2, yy + 4, v.low === v.high ? `${signed(v.estimate)} (no interval)` : interval(v), "muted-label", "end");
    }
    interactive(g, d => d.tip || `${d.group ? d.group + "\n" : ""}${d.label}${d.sub ? "\n" + d.sub : ""}\nΔ ${interval(d.value)}`, row.onClick ? d => d.onClick(d) : null);
    y += rowH;
  });
  bottomAxis(svg, x, bottom, 6, d => d > 0 ? `+${d}` : d);
  text(svg, (left + width - right) / 2, height - 4, options.axisLabel || "Difference on test (points)", "muted-label", "middle");
}
function designerName(id) { return DESIGNER[id]?.name || id; }
function designerShort(id) { return DESIGNER[id]?.short || id; }
const DESIGNER_ORDER = ["qwen30", "qwen35", "nano", "oss20", "oss120", "super", "qwen14", "qwen27", "haiku", "luna", "sonnet", "random", "seed"];
function byDesigner(a, b) { return DESIGNER_ORDER.indexOf(a.designer) - DESIGNER_ORDER.indexOf(b.designer); }

// ---- Packed archives (design atlas and code) -------------------------------------------
const packedCache = {};
async function unpack(id) {
  if (packedCache[id]) return packedCache[id];
  if (typeof DecompressionStream === "undefined") throw new Error("This browser cannot decompress the embedded design archive (DecompressionStream is missing).");
  const b64 = document.getElementById(id).textContent.trim();
  const bytes = Uint8Array.from(atob(b64), c => c.charCodeAt(0));
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
  packedCache[id] = JSON.parse(await new Response(stream).text());
  return packedCache[id];
}
let ATLAS = null;
let atlasPromise = null;
function loadAtlas() {
  if (!atlasPromise) atlasPromise = unpack("atlas-data").then(data => {
    ATLAS = data;
    ATLAS.byId = new Map(data.designs.map(d => [d.id, d]));
    ATLAS.cellById = new Map(data.cells.map(c => [c.cell, c]));
    return ATLAS;
  });
  return atlasPromise;
}
