// ---- 03 Design atlas ----------------------------------------------------------------
function openDesign(id) {
  const original = id.match(/^(mmlu|mgsm|drop|gpqa|arc)-\d+$/);
  const experiment = original ? `gpt35-${original[1]}` : id.startsWith("pan_") ? "mmlu" : id.startsWith("pmg_") ? "mgsm" : id.startsWith("pdr_") ? "drop" : id.startsWith("par_") ? "arc"
    : id.startsWith("cp2_") || id.startsWith("cp3_") ? "copilot-haiku" : id.startsWith("cpx_") ? crossoverExperiment(id) : "copilot-luna";
  state.atlasExp = experiment;
  state.atlasDesign = id;
  state.atlasDesigner = "all";
  state.atlasTrait = "any";
  state.atlasQuery = "";
  if (state.view !== "atlas") setView("atlas"); else renderAtlas();
  setTimeout(() => $("#atlas-detail")?.scrollIntoView({behavior: "smooth", block: "start"}), 60);
}
function crossoverExperiment(id) {
  if (id.startsWith("cpx_a")) return "xover-arc-luna";
  return /_for_claude-sonnet-5\.5_/.test(id) ? "xover-drop-sonnet" : "xover-drop-luna";
}
// Hosted-model experiments (Copilot arm and crossover): validation for every design, test for a few.
function isHosted(exp) { return exp.startsWith("copilot") || exp.startsWith("xover"); }
function openCopilot(cell) {
  loadAtlas().then(atlas => {
    const info = atlas.cellById.get(cell);
    if (info) openDesign(info.selected);
  });
}
function atlasDefaultY() { return isHosted(state.atlasExp) ? "validation" : "test"; }
function atlasUsesCalls() { return atlasDesigns().some(d => d.calls != null); }
function atlasX(d) { return atlasUsesCalls() ? d.calls : (d.seed ? 0 : Number(d.generation)); }
function atlasDesigns() {
  return ATLAS.designs.filter(d => d.experiment === state.atlasExp);
}
function atlasVisible(d) {
  if (d.seed && !state.atlasSeeds) return false;
  if (state.atlasQuery && !d.name.toLowerCase().includes(state.atlasQuery.toLowerCase())) return false;
  return true;
}
function atlasEmphasis(d) {
  if (state.atlasDesigner !== "all" && d.designer !== state.atlasDesigner) return false;
  if (state.atlasTrait !== "any" && !d.flags?.[state.atlasTrait]) return false;
  return true;
}
async function renderAtlas() {
  const loading = $("#atlas-loading"), body = $("#atlas-body");
  try {
    await loadAtlas();
  } catch (error) {
    loading.textContent = `Could not unpack the design archive: ${error.message}`;
    return;
  }
  loading.hidden = true;
  body.hidden = false;
  const expSelect = $("#atlas-experiment");
  if (!expSelect.options.length) {
    ATLAS.experiments.forEach(e => {
      const option = el("option", `${e.label} (${e.worker})`);
      option.value = e.id;
      expSelect.append(option);
    });
    expSelect.addEventListener("change", () => {
      state.atlasExp = expSelect.value; state.atlasDesigner = "all"; state.atlasTrait = "any"; state.atlasDesign = null;
      state.atlasY = atlasDefaultY(); renderAtlas();
    });
    $("#atlas-designer").addEventListener("change", event => { state.atlasDesigner = event.target.value; renderAtlasMap(); renderAtlasList(); });
    $("#atlas-y").addEventListener("change", event => { state.atlasY = event.target.value; renderAtlasMap(); renderAtlasList(); });
    const traitSelect = $("#atlas-trait");
    [["any", "Any"], ...TRAITS.map(t => [t[0], t[1]])].forEach(([value, label]) => { const o = el("option", label); o.value = value; traitSelect.append(o); });
    traitSelect.addEventListener("change", event => { state.atlasTrait = event.target.value; renderAtlasMap(); renderAtlasList(); });
    $("#atlas-seeds").addEventListener("change", event => { state.atlasSeeds = event.target.checked; renderAtlasMap(); renderAtlasList(); });
    $("#atlas-search").addEventListener("input", event => { state.atlasQuery = event.target.value; renderAtlasMap(); renderAtlasList(); });
    const key = clear($("#atlas-trait-key"));
    TRAITS.forEach(([, label, description]) => { const item = el("div"); item.append(el("b", `${label}: `), document.createTextNode(description)); key.append(item); });
  }
  expSelect.value = state.atlasExp;
  const designers = [...new Set(atlasDesigns().filter(d => !d.seed).map(d => d.designer))].sort((a, b) => DESIGNER_ORDER.indexOf(a) - DESIGNER_ORDER.indexOf(b));
  const designerSelect = clear($("#atlas-designer"));
  [["all", "All designers"], ...designers.map(d => [d, designerName(d)])].forEach(([value, label]) => { const o = el("option", label); o.value = value; designerSelect.append(o); });
  designerSelect.value = state.atlasDesigner;
  $("#atlas-y").value = state.atlasY;
  $("#atlas-trait").value = state.atlasTrait;
  $("#atlas-seeds").checked = state.atlasSeeds;
  $("#atlas-search").value = state.atlasQuery;
  if (!state.atlasDesign || !ATLAS.byId.has(state.atlasDesign) || ATLAS.byId.get(state.atlasDesign).experiment !== state.atlasExp) {
    const cells = ATLAS.cells.filter(c => c.experiment === state.atlasExp);
    const best = cells.map(c => ATLAS.byId.get(c.selected)).sort((a, b) => (b.test ?? b.validation) - (a.test ?? a.validation))[0];
    state.atlasDesign = best.id;
  }
  renderAtlasGallery();
  renderAtlasMap();
  renderAtlasList();
  renderAtlasDetail();
  renderAtlasHeat();
}
function cellLabel(cell) {
  const info = ATLAS.cellById.get(cell);
  if (!info) return cell;
  return isHosted(info.experiment) ? info.label : designerName(info.designer);
}
function renderAtlasGallery() {
  const exp = EXPERIMENT[state.atlasExp];
  const cells = ATLAS.cells.filter(c => c.experiment === state.atlasExp);
  $("#atlas-gallery-sub").textContent = `${exp.label} · ${exp.worker} worker · ${exp.protocol}. Chosen on validation only. Click a card for the full diagram, rationale and code.`;
  const host = clear($("#atlas-gallery"));
  cells.sort((a, b) => byDesigner(a, b) || a.cell.localeCompare(b.cell)).forEach(cell => {
    const design = ATLAS.byId.get(cell.selected);
    const card = el("button", null, "mini");
    card.setAttribute("aria-pressed", String(design.id === state.atlasDesign));
    const head = el("div", null, "mini-head");
    head.append(el("span", cellLabel(cell.cell)), el("span", design.test != null ? `test ${pct(design.test)}` : `val ${pct(design.validation)}`));
    card.append(head, el("strong", `${design.name} · g${design.generation}`));
    const diagram = el("div");
    card.append(diagram);
    host.append(card);
    drawDiagram(diagram, ATLAS.graphs[design.hash], {compact: true, maxHeight: 230});
    card.addEventListener("click", () => { state.atlasDesign = design.id; renderAtlasGallery(); renderAtlasMap(); renderAtlasList(); renderAtlasDetail(); });
  });
}
function renderAtlasMap() {
  const rows = atlasDesigns().filter(atlasVisible);
  const y = state.atlasY;
  const byCalls = atlasUsesCalls();
  const plotted = rows.filter(d => d[y] != null && atlasX(d) != null && !Number.isNaN(atlasX(d)));
  const hidden = rows.length - plotted.length;
  const exp = EXPERIMENT[state.atlasExp];
  $("#atlas-map-sub").textContent = `${plotted.length} designs · x = ${byCalls ? `worker calls per ${state.atlasExp === "arc" ? "task" : "question"} on validation (log)` : "generation (no call counts stored; seeds at 0)"} · y = ${y} ${exp.metric === "F1" ? "F1" : "score"}${hidden ? ` · ${hidden} without a ${y} score hidden` : ""}.`;
  const {svg, width, height} = chart("#atlas-map", 330, 300);
  const x = byCalls
    ? d3.scaleLog().domain([Math.max(0.5, d3.min(plotted, d => d.calls) * 0.8 || 1), (d3.max(plotted, d => d.calls) || 10) * 1.25]).range([40, width - 10]).clamp(true)
    : d3.scaleLinear().domain([-1, (d3.max(plotted, atlasX) || 10) + 1]).range([40, width - 10]);
  const yScale = d3.scaleLinear().domain(d3.extent(plotted, d => d[y])).nice().range([height - 32, 10]);
  yGrid(svg, yScale, 40, width - 10, 5);
  leftAxis(svg, yScale, 40, 5);
  const ticks = byCalls ? [0.5, 1, 2, 5, 10, 20, 50, 100, 200].filter(t => t >= x.domain()[0] && t <= x.domain()[1]) : x.ticks(6).filter(t => t >= 0);
  svg.append("g").attr("class", "axis").attr("transform", `translate(0,${height - 32})`).call(d3.axisBottom(x).tickValues(ticks).tickFormat(d3.format("~g")).tickSize(4).tickPadding(7));
  text(svg, (40 + width - 10) / 2, height - 3, byCalls ? "Worker calls per question (log)" : "Generation", "muted-label", "middle");
  const fill = d => {
    if (d.seed) return "var(--cp-surface)";
    if (!atlasEmphasis(d)) return "var(--cp-border)";
    if (d.significance === "better") return "var(--cp-success)";
    if (d.significance === "worse") return "var(--cp-danger)";
    if (isHosted(state.atlasExp)) return "var(--cp-accent)";
    return d.test == null ? "var(--cp-surface)" : "var(--cp-border-strong)";
  };
  const order = [...plotted].sort((a, b) => atlasEmphasis(a) - atlasEmphasis(b) || a.selected - b.selected);
  const points = svg.append("g").selectAll("circle").data(order).join("circle")
    .attr("cx", d => x(atlasX(d))).attr("cy", d => yScale(d[y]))
    .attr("r", d => d.id === state.atlasDesign ? 8 : d.selected ? 6 : 4)
    .attr("fill", fill).attr("opacity", d => atlasEmphasis(d) ? 1 : .35)
    .attr("stroke", d => d.id === state.atlasDesign ? "var(--cp-accent)" : d.selected ? "var(--cp-text)" : d.seed ? "var(--cp-text-muted)" : "var(--cp-surface)")
    .attr("stroke-width", d => d.id === state.atlasDesign ? 3 : d.selected ? 2 : 1);
  interactive(points, d => `${d.name}\n${d.seed ? "Hand-designed seed" : `${designerName(d.designer)} · generation ${d.generation}`}${d.selected ? " · selected" : ""}\nvalidation ${pct(d.validation)} · test ${pct(d.test)}${d.calls != null ? ` · ${d.calls} calls/q` : ""}`,
    d => { state.atlasDesign = d.id; renderAtlasGallery(); renderAtlasMap(); renderAtlasList(); renderAtlasDetail(); });
  const legend = clear($("#atlas-map-legend"));
  const items = isHosted(state.atlasExp)
    ? [["dot", "Generated design"], ["dot hollow", "Seed"], ["dot ring", "Selected on validation"]]
    : [["dot good", "Better than strongest seed"], ["dot neutral", "No clear difference"], ["dot bad", "Worse"], ["dot hollow", "Seed / untested"], ["dot ring", "Selected on validation"]];
  items.forEach(([cls, label]) => { const s = el("span"); s.append(el("i", null, cls), document.createTextNode(label)); legend.append(s); });
}
function renderAtlasList() {
  const y = state.atlasY;
  const rows = atlasDesigns().filter(atlasVisible).filter(atlasEmphasis)
    .sort((a, b) => (b[y] ?? -1) - (a[y] ?? -1));
  const host = clear($("#atlas-list"));
  if (!rows.length) { host.append(el("p", "No designs match these filters.", "empty")); return; }
  rows.slice(0, 400).forEach(d => {
    const button = el("button", null, "design-row");
    button.setAttribute("aria-pressed", String(d.id === state.atlasDesign));
    const label = el("span", d.name);
    label.append(el("small", d.seed ? `Seed · ${cellLabel(d.cell)}` : `${cellLabel(d.cell)} · g${d.generation}${d.selected ? " · selected" : ""}`));
    button.append(label, el("span", `val ${pct(d.validation)}`, "num"), el("span", `test ${pct(d.test)}`, "num"));
    button.addEventListener("click", () => { state.atlasDesign = d.id; renderAtlasGallery(); renderAtlasMap(); renderAtlasList(); renderAtlasDetail(); });
    host.append(button);
  });
}
async function renderAtlasDetail() {
  const d = ATLAS.byId.get(state.atlasDesign);
  const host = clear($("#atlas-detail"));
  if (!d) { host.append(el("p", "Select a design.", "empty")); return; }
  const exp = EXPERIMENT[d.experiment];
  host.append(el("div", `${exp.label} · ${d.seed ? "HAND-DESIGNED SEED" : `${cellLabel(d.cell).toUpperCase()} · GENERATION ${d.generation}`}`, "eyebrow"));
  const title = el("h2", d.name);
  title.style.fontSize = "22px";
  host.append(title);
  const strip = el("div", null, "score-strip");
  const unit = d.experiment === "arc" ? "task" : "question";
  [["Validation", pct(d.validation)], ["Test", d.test == null ? "not tested" : pct(d.test)],
    [`Worker calls / ${unit}`, d.calls ?? "–"], [`Tokens / ${unit}`, d.tokens ? d3.format(",")(d.tokens) : "–"],
    ...(d.credits != null ? [["Credits / question", d.credits]] : [])].forEach(([label, value]) => {
    const item = el("div");
    item.append(el("strong", String(value)), el("span", label));
    strip.append(item);
  });
  host.append(strip);
  const tags = el("div", null, "chips");
  if (d.selected) tags.append(el("span", "Selected on validation", "chip on"));
  if (d.tied) tags.append(el("span", "Validation tie", "chip"));
  if (d.significance) {
    const ref = SHORT_REF[DATA.panels[d.experiment]?.strongest];
    tags.append(el("span", `${d.significance === "better" ? "Better than" : d.significance === "worse" ? "Worse than" : "Level with"} ${ref}: ${interval(d.vsStrongest)}`,
      `chip ${d.significance === "better" ? "good" : d.significance === "worse" ? "bad" : ""}`));
  }
  if (d.broken) tags.append(el("span", "Below the broken threshold", "chip bad"));
  host.append(tags);
  const diagramWrap = el("div");
  diagramWrap.style.margin = "16px 0 6px";
  host.append(diagramWrap);
  drawDiagram(diagramWrap, ATLAS.graphs[d.hash], {label: `Diagram of ${d.name}`});
  const legend = el("div", null, "legend");
  [["Solid: data flows", "line-key neutral"], ["Dotted: decides / gates", "line-key dotted"]].forEach(([label, cls]) => { const s = el("span"); s.append(el("i", null, cls), document.createTextNode(label)); legend.append(s); });
  legend.append(el("span", "×N copies · loop = reads its own output · dashed box = chosen by another worker · red box = answer before reasoning"));
  host.append(legend);
  const traitsBox = el("div");
  traitsBox.style.marginTop = "12px";
  traitChips(d.flags, traitsBox, d.experiment);
  host.append(traitsBox);
  const siblings = ATLAS.designs.filter(x => x.cell === d.cell && !x.seed).sort((a, b) => a.generation - b.generation || a.attempt - b.attempt);
  const index = siblings.findIndex(x => x.id === d.id);
  const nav = el("div", null, "controls");
  nav.style.marginTop = "14px";
  const prev = el("button", "← Previous generation"), next = el("button", "Next generation →"), best = el("button", "This search's selection");
  prev.disabled = index <= 0; next.disabled = index < 0 || index >= siblings.length - 1;
  prev.addEventListener("click", () => { state.atlasDesign = siblings[index - 1].id; renderAtlasMap(); renderAtlasList(); renderAtlasDetail(); });
  next.addEventListener("click", () => { state.atlasDesign = siblings[Math.max(0, index + 1)].id; renderAtlasMap(); renderAtlasList(); renderAtlasDetail(); });
  best.addEventListener("click", () => { state.atlasDesign = ATLAS.cellById.get(d.cell).selected; renderAtlasGallery(); renderAtlasMap(); renderAtlasList(); renderAtlasDetail(); });
  nav.append(prev, next, best);
  host.append(nav);
  const rationale = el("details"), code = el("details");
  rationale.append(el("summary", "Designer's rationale"));
  code.append(el("summary", "Python code (displayed, never executed)"));
  host.append(rationale, code);
  const fill = async () => {
    try {
      const blob = await unpack("code-data");
      const entry = blob[d.hash];
      if (!rationale.querySelector(".rationale")) rationale.append(el("div", entry.thought || "No rationale stored.", "rationale"));
      if (!code.querySelector("pre")) code.append(el("pre", entry.code));
    } catch (error) {
      code.append(el("p", `Could not unpack code: ${error.message}`, "empty"));
    }
  };
  rationale.addEventListener("toggle", fill, {once: true});
  code.addEventListener("toggle", fill, {once: true});
  host.append(el("p", `Design id ${d.id} · ${d.seed ? "seed agent from the ADAS archive" : `designed by ${designerName(d.designer)}`}`, "footnote mono"));
}
function renderAtlasHeat() {
  const rows = DATA.motifs.filter(m => m.experiment === state.atlasExp).sort(byDesigner);
  const host = clear($("#atlas-heat"));
  const table = el("table");
  const head = el("tr");
  ["Designer", "Designs", ...TRAITS.map(t => t[1]), "Median roles", "Median statements"].forEach(h => { const th = el("th", h); th.scope = "col"; head.append(th); });
  const thead = el("thead"); thead.append(head); table.append(thead);
  const body = el("tbody");
  rows.forEach(row => {
    const tr = el("tr");
    const name = el("th", designerName(row.designer)); name.scope = "row"; name.style.background = "none"; name.style.color = "var(--cp-text)";
    tr.append(name, el("td", String(row.n), "numeric"));
    TRAITS.forEach(([key, label]) => {
      const share = traitApplies(key, state.atlasExp) ? row[key] : null;
      const td = el("td", share == null ? "n/a" : share ? `${Math.round(share * 100)}%` : "–", "cell");
      td.style.background = share ? `color-mix(in srgb, var(--cp-accent) ${Math.round(8 + share * 62)}%, transparent)` : "";
      if (share > 0.55) td.style.color = "var(--cp-accent-fg)";
      td.tabIndex = 0;
      td.title = `${designerName(row.designer)}: ${Math.round(share * 100)}% of designs have “${label}”. Click to filter the map.`;
      const activate = () => { state.atlasDesigner = row.designer; state.atlasTrait = key; $("#atlas-designer").value = row.designer; $("#atlas-trait").value = key; renderAtlasMap(); renderAtlasList(); $("#atlas-map").scrollIntoView({behavior: "smooth", block: "center"}); };
      td.addEventListener("click", activate);
      td.addEventListener("keydown", event => { if (event.key === "Enter") activate(); });
      tr.append(td);
    });
    tr.append(el("td", fmt(row.medianRoles), "numeric"), el("td", String(Math.round(row.medianStatements)), "numeric"));
    body.append(tr);
  });
  table.append(body);
  host.append(table);
}
