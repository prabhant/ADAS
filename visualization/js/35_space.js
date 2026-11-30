// ---- 04 Design space: embeddings, similarity, clustering ----------------------------
const SP_COLORS = ["accent", "link", "success", "warning"];
const SP_SHAPES = [d3.symbolCircle, d3.symbolSquare, d3.symbolTriangle, d3.symbolDiamond];
const SP_LAYER_SHORT = {structural: "Rule-based", tree: "AST pq-grams", graph: "Dataflow WL", tokens: "Tokens", prompts: "Prompts", code: "Neural code", rationale: "Rationale", behaviour: "Behaviour"};
const SP_EXPERIMENT_SHORT = {mmlu: "MMLU", mgsm: "MGSM", drop: "DROP", arc: "ARC", "copilot-haiku": "Copilot · Haiku", "copilot-luna": "Copilot · Luna",
  "xover-drop-luna": "DROP-hard · Luna", "xover-drop-sonnet": "DROP-hard · Sonnet", "xover-arc-luna": "ARC-hard · Luna"};
const spState = {scope: "all", layer: null, color: "experiment", highlight: null, design: null, query: ""};
let SPACE = null;

function spMembers(scope) {
  const experiments = SPACE?.scopes.find(s => s.id === scope)?.experiments;
  return ATLAS.designs.filter(d => scope === "all" || (experiments ? experiments.includes(d.experiment) : d.experiment === scope));
}
function spLayers(scope) {
  const maps = SPACE.maps[scope] || {};
  return SPACE.layers.filter(l => maps[l.id]);
}
function spPoints(scope, layer) {
  const map = SPACE.maps[scope]?.[layer];
  if (!map) return [];
  const members = spMembers(scope);
  const pick = list => list.find(d => !d.seed && d.selected) || list.find(d => !d.seed) || list[0];
  if (map.hashes) {
    const byHash = d3.group(members, d => d.hash);
    return map.hashes.map((h, i) => {
      const designs = byHash.get(h) || [];
      return {key: h, x: map.x[i], y: map.y[i], cluster: map.cluster[i], designs, rep: pick(designs)};
    }).filter(p => p.designs.length);
  }
  const byId = new Map(members.map(d => [d.id, d]));
  return map.ids.map((id, i) => ({key: id, x: map.x[i], y: map.y[i], cluster: map.cluster[i], designs: [byId.get(id)], rep: byId.get(id)}))
    .filter(p => p.rep);
}
function spCategory(point) {
  const d = point.rep;
  switch (spState.color) {
    case "experiment": return d.seed && point.designs.some(x => x.experiment !== d.experiment) ? "seed" : d.experiment.startsWith("gpt35") ? "gpt35" : d.experiment;
    case "designer": return d.seed ? "seed" : d.designer;
    case "run": return d.seed ? "seed" : d.cell;
    case "cluster": return `Cluster ${point.cluster + 1}`;
    case "kind": {
      if (d.seed) return "seed";
      const info = SPACE.designs[d.id];
      return !info ? "other" : info.duplicate ? "Near-identical" : info.promptOnly ? "Prompt-only edit" : "New structure";
    }
    case "selected": return d.seed ? "seed" : point.designs.some(x => x.selected) ? "Selected on validation" : "Other designs";
    default: return null;
  }
}
function spCategoryLabel(value) {
  if (value === "seed") return "Hand-designed seed";
  if (value === "gpt35") return "Original ADAS (GPT-3.5)";
  if (spState.color === "designer") return designerName(value);
  if (spState.color === "experiment") return EXPERIMENT[value]?.label || value;
  if (spState.color === "run") {
    const info = ATLAS.cellById.get(value);
    return info ? `${cellLabel(value)} · ${SP_EXPERIMENT_SHORT[info.experiment] || EXPERIMENT[info.experiment]?.label || info.experiment}` : value;
  }
  return value;
}
function spStyles(points) {
  if (["score", "novelty"].includes(spState.color)) {
    const value = p => spState.color === "score" ? p.rep.validation : SPACE.designs[p.rep.id]?.novelty;
    const values = points.map(value).filter(v => v != null);
    const scale = d3.scaleLinear().domain(d3.extent(values)).range([color("border"), color("accent")]).interpolate(d3.interpolateRgb);
    return {kind: "sequential", value, scale, extent: d3.extent(values)};
  }
  const counts = d3.rollup(points, v => v.length, spCategory);
  const fixed = {"Near-identical": "danger", "Prompt-only edit": "warning", "New structure": "border-strong", "Selected on validation": "accent", "Other designs": "border-strong"};
  const order = [...counts.keys()].filter(k => k !== "seed").sort((a, b) => counts.get(b) - counts.get(a));
  const style = new Map();
  order.forEach((key, i) => {
    const s = fixed[key] ? {fill: `var(--cp-${fixed[key]})`, shape: d3.symbolCircle} : {fill: `var(--cp-${SP_COLORS[i % 4]})`, shape: SP_SHAPES[Math.floor(i / 4) % 4]};
    style.set(key, s);
  });
  if (counts.has("seed")) style.set("seed", {fill: "var(--cp-surface)", shape: d3.symbolCircle, hollow: true});
  return {kind: "categorical", style, counts, order: [...order, ...(counts.has("seed") ? ["seed"] : [])]};
}

async function renderSpace() {
  try { await loadAtlas(); } catch (error) { $("#sp-loading").textContent = `Could not unpack the design archive: ${error.message}`; return; }
  SPACE = ATLAS.space;
  if (!SPACE) { $("#sp-loading").textContent = "No similarity data in this build."; return; }
  $("#sp-loading").hidden = true;
  $("#sp-body").hidden = false;
  const scopeSelect = $("#sp-scope");
  if (!scopeSelect.options.length) {
    SPACE.scopes.forEach(s => { const o = el("option", s.label); o.value = s.id; scopeSelect.append(o); });
    scopeSelect.addEventListener("change", () => {
      spState.scope = scopeSelect.value; spState.highlight = null; spState.design = null;
      spState.color = spState.scope === "all" ? "experiment" : "designer";
      renderSpace();
    });
    $("#sp-layer").addEventListener("change", event => { spState.layer = event.target.value; spState.highlight = null; renderSpaceAll(); });
    $("#sp-color").addEventListener("change", event => { spState.color = event.target.value; spState.highlight = null; renderSpaceMap(); });
    $("#sp-search").addEventListener("input", event => { spState.query = event.target.value.toLowerCase(); renderSpaceMap(); });
  }
  scopeSelect.value = spState.scope;
  const layers = spLayers(spState.scope);
  if (!spState.layer || !layers.some(l => l.id === spState.layer)) spState.layer = layers.find(l => l.id === "code")?.id || layers[0].id;
  const layerSelect = clear($("#sp-layer"));
  layers.forEach(l => { const o = el("option", `${l.label} · ${l.family}`); o.value = l.id; layerSelect.append(o); });
  layerSelect.value = spState.layer;
  const colorSelect = $("#sp-color");
  [...colorSelect.options].forEach(o => {
    const scopeExperiments = SPACE.scopes.find(x => x.id === spState.scope)?.experiments;
    o.disabled = (o.value === "experiment" && scopeExperiments != null && scopeExperiments.length < 2)
      || (["kind", "novelty"].includes(o.value) && spState.scope === "gpt35");
  });
  if ([...colorSelect.options].find(o => o.value === spState.color)?.disabled) spState.color = "designer";
  colorSelect.value = spState.color;
  renderSpaceMetrics();
  renderSpaceAll();
  renderSpaceStatic();
}
function renderSpaceAll() {
  renderSpaceMap();
  renderSpaceSide();
  renderSpaceTendency();
  renderSpaceNmi();
  renderSpaceClusters();
  renderSpaceMantel();
}
function renderSpaceMetrics() {
  const fp = SPACE.fingerprints.all || {};
  const best = Object.entries(fp).filter(([, v]) => v.designerCross != null).sort((a, b) => b[1].designerCross - a[1].designerCross)[0];
  const behaviourRho = ["mmlu", "mgsm", "drop", "arc", "copilot-haiku", "copilot-luna"].map(e => {
    const m = SPACE.mantel[e];
    if (!m) return null;
    const i = m.layers.indexOf("behaviour"), j = m.layers.indexOf("code");
    return i < 0 || j < 0 ? null : {e, rho: m.rho[j][i]};
  }).filter(Boolean);
  const cost = SPACE.dynamics.cost;
  const share = e => cost[e] && cost[e].total ? (cost[e].duplicate + cost[e].promptOnly) / cost[e].total : 0;
  const vllmShare = ["mmlu", "mgsm", "drop", "arc"].map(share);
  const metrics = [
    ["Distinct designs embedded", d3.format(",")(new Set(ATLAS.designs.map(d => d.hash)).size), "7 static views + behaviour · pq-grams vs exact tree edit distance ρ = " + SPACE.teds.rho],
    ["Designer named from other runs", best ? `${Math.round(best[1].designerCross * 100)}%` : "–", best ? `${SP_LAYER_SHORT[best[0]]} · null ${Math.round(best[1].designerCrossNull * 100)}% · across tasks` : "", "accent"],
    ["Code similarity → error overlap", `${d3.min(behaviourRho, r => r.rho).toFixed(2)} to ${d3.max(behaviourRho, r => r.rho).toFixed(2)}`, "Mantel ρ, neural code vs behaviour, per experiment"],
    ["Calls on near-copies (open models)", `${Math.round(d3.min(vllmShare) * 100)}–${Math.round(d3.max(vllmShare) * 100)}%`, `Near-identical or prompt-only · Copilot Haiku ${Math.round(share("copilot-haiku") * 100)}%`],
  ];
  const host = clear($("#sp-metrics"));
  metrics.forEach(([label, value, detail, cls]) => {
    const card = el("article", null, "metric");
    card.append(el("div", label, "label"), el("div", value, `value${cls ? " " + cls : ""}`), el("div", detail, "detail"));
    host.append(card);
  });
}
function renderSpaceMap() {
  const points = spPoints(spState.scope, spState.layer);
  const layer = SPACE.layers.find(l => l.id === spState.layer);
  const scope = SPACE.scopes.find(s => s.id === spState.scope);
  $("#sp-map-title").textContent = `${layer.label} · ${scope.label}`;
  const clusters = SPACE.clusters[spState.scope]?.[spState.layer];
  $("#sp-map-sub").textContent = `${points.length} ${layer.id === "behaviour" ? "designs" : "distinct designs"} · ${clusters?.k > 1 ? `${clusters.k} clusters (Ward on MDS)` : "no clusters of useful size"} · ${layer.family}`;
  const {svg, width, height} = chart("#sp-map", 520, 300);
  const pad = 18;
  const x = d3.scaleLinear().domain(d3.extent(points, p => p.x)).nice().range([pad, width - pad]);
  const y = d3.scaleLinear().domain(d3.extent(points, p => p.y)).nice().range([height - pad, pad]);
  const styles = spStyles(points);
  const matchesQuery = p => !spState.query || p.designs.some(d => d.name.toLowerCase().includes(spState.query));
  const emphasised = p => (!spState.highlight || spCategory(p) === spState.highlight) && matchesQuery(p);
  const selectedPoint = spState.design ? points.find(p => p.designs.some(d => d.id === spState.design)) : null;
  // Neighbour lines first, under the points.
  if (selectedPoint) {
    const neighbours = SPACE.neighbours[spState.scope]?.[spState.layer]?.[spState.design] || [];
    neighbours.forEach(([id]) => {
      const target = points.find(p => p.designs.some(d => d.id === id));
      if (target && target !== selectedPoint) svg.append("line").attr("x1", x(selectedPoint.x)).attr("y1", y(selectedPoint.y)).attr("x2", x(target.x)).attr("y2", y(target.y))
        .attr("stroke", "var(--cp-accent)").attr("stroke-width", 1.2).attr("opacity", .6);
    });
  }
  const ordered = [...points].sort((a, b) => emphasised(a) - emphasised(b));
  const symbols = svg.append("g").selectAll("path").data(ordered).join("path")
    .attr("transform", p => `translate(${x(p.x)},${y(p.y)})`)
    .attr("d", p => {
      const size = p === selectedPoint ? 150 : p.designs.some(d => d.selected) ? 70 : 34;
      const shape = styles.kind === "categorical" ? styles.style.get(spCategory(p))?.shape || d3.symbolCircle : d3.symbolCircle;
      return d3.symbol().type(shape).size(size)();
    })
    .attr("fill", p => {
      if (styles.kind === "sequential") { const v = styles.value(p); return v == null ? "var(--cp-surface)" : styles.scale(v); }
      return styles.style.get(spCategory(p))?.fill || "var(--cp-border-strong)";
    })
    .attr("stroke", p => p === selectedPoint ? "var(--cp-text)" : (styles.kind === "categorical" && styles.style.get(spCategory(p))?.hollow) || p.rep.seed ? "var(--cp-text-muted)" : p.designs.some(d => d.selected) ? "var(--cp-text)" : "none")
    .attr("stroke-width", p => p === selectedPoint ? 2.5 : 1.2)
    .attr("opacity", p => emphasised(p) ? .92 : .12);
  interactive(symbols, p => {
    const d = p.rep, info = SPACE.designs[d.id];
    const where = d.seed ? `Seed · used in ${p.designs.length} cell${p.designs.length === 1 ? "" : "s"}` : `${designerName(d.designer)} · ${EXPERIMENT[d.experiment]?.label || d.experiment} · gen ${d.generation}`;
    return `${d.name}\n${where}\nvalidation ${pct(d.validation)} · test ${pct(d.test)}${info ? `\nnovelty ${info.novelty} · ${info.duplicate ? "near-identical to an earlier design" : info.promptOnly ? "prompt-only edit" : "new structure"}` : ""}\ncluster ${p.cluster + 1}`;
  }, p => { spState.design = p.rep.id; renderSpaceMap(); renderSpaceSide(); });
  const legend = clear($("#sp-legend"));
  if (styles.kind === "categorical") {
    styles.order.slice(0, 18).forEach(key => {
      const s = styles.style.get(key);
      const item = el("button", null, "chip");
      item.style.cursor = "pointer";
      if (spState.highlight === key) item.classList.add("on");
      const icon = d3.create("svg").attr("width", 12).attr("height", 12).style("vertical-align", "middle").style("margin-right", "5px");
      icon.append("path").attr("transform", "translate(6,6)").attr("d", d3.symbol().type(s.shape).size(48)()).attr("fill", s.fill).attr("stroke", s.hollow ? "var(--cp-text-muted)" : "none");
      item.append(icon.node(), document.createTextNode(`${spCategoryLabel(key)} (${styles.counts.get(key)})`));
      item.addEventListener("click", () => { spState.highlight = spState.highlight === key ? null : key; renderSpaceMap(); });
      legend.append(item);
    });
    if (styles.order.length > 18) legend.append(el("span", `+${styles.order.length - 18} more`));
  } else {
    legend.append(el("span", `${spState.color === "score" ? "Validation score" : "Novelty (distance to the nearest earlier design)"}: ${fmt(styles.extent[0])} → ${fmt(styles.extent[1])} (grey → rose)`));
  }
}
function spNeighbourRow(host, id, distance) {
  const d = ATLAS.byId.get(id);
  if (!d) return;
  const row = el("div", null, "stat-pair");
  const name = el("button", d.name, "source");
  name.title = "Show its neighbours";
  name.addEventListener("click", () => { spState.design = id; renderSpaceMap(); renderSpaceSide(); });
  const left = el("span");
  left.append(name, el("div", d.seed ? "Seed" : `${designerShort(d.designer)} · gen ${d.generation} · val ${pct(d.validation)}`, "small muted"));
  const right = el("strong", `${(1 - distance).toFixed(2)}`);
  right.title = `distance ${distance}`;
  row.append(left, right);
  host.append(row);
}
function renderSpaceSide() {
  const host = clear($("#sp-side"));
  const layer = SPACE.layers.find(l => l.id === spState.layer);
  const clusters = SPACE.clusters[spState.scope]?.[spState.layer] || {};
  const fp = SPACE.fingerprints[spState.scope]?.[spState.layer] || {};
  host.append(el("div", `${layer.family} · ${layer.label}`.toUpperCase(), "eyebrow"));
  host.append(el("p", layer.description));
  if (["prompts", "code", "rationale"].includes(layer.id) && SPACE.models.length) host.append(el("p", `Model: ${layer.id === "code" ? SPACE.models[0] : SPACE.models[1]}, run locally.`, "footnote"));
  [["Clusters (Ward on MDS)", clusters.k > 1 ? `${clusters.k} · silhouette ${clusters.mdsSilhouette} vs ${clusters.nullSilhouette} null` : "none of useful size"],
    ["Clusters ↔ designer (NMI)", clusters.nmiDesigner ?? "–"],
    ["Designer from neighbours", fp.designer != null ? `${Math.round(fp.designer * 100)}% (chance ${Math.round(fp.designerChance * 100)}%)` : "–"],
    ["…from other runs only", fp.designerCross != null ? `${Math.round(fp.designerCross * 100)}% (null ${Math.round(fp.designerCrossNull * 100)}%)` : "n/a: one run per designer"]]
    .forEach(([label, value]) => { const pair = el("div", null, "stat-pair"); pair.append(el("span", label), el("strong", String(value))); host.append(pair); });
  const d = spState.design ? ATLAS.byId.get(spState.design) : null;
  if (!d) { host.append(el("p", "Click a point to see its nearest neighbours under this embedding.", "empty")); return; }
  const selectedHead = el("div", "SELECTED DESIGN", "eyebrow");
  selectedHead.style.marginTop = "18px";
  host.append(selectedHead);
  host.append(el("h3", d.name));
  const info = SPACE.designs[d.id];
  host.append(el("p", `${d.seed ? "Hand-designed seed" : `${designerName(d.designer)} · ${EXPERIMENT[d.experiment]?.label} · generation ${d.generation}`} · validation ${pct(d.validation)} · test ${pct(d.test)}${info ? ` · ${info.duplicate ? "near-identical to an earlier design" : info.promptOnly ? "prompt-only edit of an earlier design" : "new structure"}` : ""}`));
  const diagram = el("div");
  host.append(diagram);
  drawDiagram(diagram, ATLAS.graphs[d.hash], {compact: true, maxHeight: 180});
  const neighbours = SPACE.neighbours[spState.scope]?.[spState.layer]?.[d.id];
  if (neighbours) {
    const nearHead = el("div", `NEAREST UNDER ${SP_LAYER_SHORT[spState.layer].toUpperCase()} (SIMILARITY = 1 − DISTANCE)`, "eyebrow");
    nearHead.style.marginTop = "12px";
    host.append(nearHead);
    neighbours.forEach(([id, distance]) => spNeighbourRow(host, id, distance));
  } else {
    host.append(el("p", spState.scope === "all" || spState.scope === "gpt35" ? "Neighbour lists are computed within one experiment. Pick an experiment scope to see them." : "No neighbours stored for this design.", "footnote"));
  }
  const open = el("button", "Open in the design atlas →");
  open.style.marginTop = "12px";
  open.addEventListener("click", () => openDesign(d.id));
  host.append(open);
}
function renderSpaceTendency() {
  const scope = spState.scope, layers = spLayers(scope), clusters = SPACE.clusters[scope];
  const {svg, width} = chart("#sp-tendency", 60 + layers.length * 28, 360);
  const x = d3.scaleLinear().domain([0, 0.7]).range([130, width - 50]);
  const bottom = 16 + layers.length * 28;
  xGrid(svg, x, bottom, 6, 7);
  layers.forEach((layer, i) => {
    const c = clusters[layer.id], yy = 20 + i * 28, g = svg.append("g").datum({layer, c});
    text(g, 120, yy + 4, layer.label, layer.id === spState.layer ? "chart-label accent-label" : "chart-label", "end");
    if (!c || c.mdsSilhouette == null) { text(g, x(0) + 6, yy + 4, "no clusters of useful size", "muted-label"); return; }
    g.append("line").attr("x1", x(c.nullSilhouette)).attr("x2", x(c.mdsSilhouette)).attr("y1", yy).attr("y2", yy).attr("stroke", "var(--cp-accent)").attr("stroke-width", 2);
    g.append("circle").attr("cx", x(c.nullSilhouette)).attr("cy", yy).attr("r", 5).attr("fill", "var(--cp-surface)").attr("stroke", "var(--cp-text-muted)").attr("stroke-width", 1.5);
    g.append("circle").attr("cx", x(c.mdsSilhouette)).attr("cy", yy).attr("r", 5).attr("fill", "var(--cp-accent)");
    text(g, width - 4, yy + 4, `k=${c.k}`, "muted-label", "end");
    interactive(g, d => `${d.layer.label}\nBest partition: ${d.c.k} clusters, silhouette ${d.c.mdsSilhouette} (MDS space; ${d.c.silhouette} on the original distance)\nStructureless null: ${d.c.nullSilhouette}`,
      d => { spState.layer = d.layer.id; $("#sp-layer").value = d.layer.id; renderSpaceAll(); });
  });
  bottomAxis(svg, x, bottom, 7);
  text(svg, (130 + width - 50) / 2, bottom + 30, "Silhouette (higher = tighter, better separated groups)", "muted-label", "middle");
}
function renderSpaceNmi() {
  const scope = spState.scope, layers = spLayers(scope), clusters = SPACE.clusters[scope];
  const keys = [["nmiDesigner", "Designer", "accent", d3.symbolCircle], ["nmiRun", "Run", "link", d3.symbolSquare], ["nmiExperiment", "Experiment", "success", d3.symbolTriangle]];
  const {svg, width} = chart("#sp-nmi", 40 + layers.length * 28, 360);
  const x = d3.scaleLinear().domain([0, 1]).range([130, width - 20]);
  const bottom = 16 + layers.length * 28;
  xGrid(svg, x, bottom, 6, 5);
  layers.forEach((layer, i) => {
    const c = clusters[layer.id] || {}, yy = 20 + i * 28;
    text(svg, 120, yy + 4, layer.label, layer.id === spState.layer ? "chart-label accent-label" : "chart-label", "end");
    keys.forEach(([key, label, fill, shape], k) => {
      if (c[key] == null || c.k <= 1) return;
      const g = svg.append("path").datum({layer, key, label, value: c[key]}).attr("transform", `translate(${x(c[key])},${yy + (k - 1) * 4})`)
        .attr("d", d3.symbol().type(shape).size(60)()).attr("fill", `var(--cp-${fill})`).attr("opacity", .9);
      interactive(g, d => `${d.layer.label}: clusters vs ${d.label.toLowerCase()}, NMI ${d.value}`);
    });
  });
  bottomAxis(svg, x, bottom, 5);
  const legend = clear($("#sp-nmi-legend"));
  keys.forEach(([, label, fill, shape]) => {
    const s = el("span");
    const icon = d3.create("svg").attr("width", 12).attr("height", 12).style("vertical-align", "middle").style("margin-right", "5px");
    icon.append("path").attr("transform", "translate(6,6)").attr("d", d3.symbol().type(shape).size(48)()).attr("fill", `var(--cp-${fill})`);
    s.append(icon.node(), document.createTextNode(label));
    legend.append(s);
  });
}
function renderSpaceClusters() {
  const map = SPACE.maps[spState.scope]?.[spState.layer];
  const summary = map?.summary || [];
  const layer = SPACE.layers.find(l => l.id === spState.layer);
  $("#sp-clusters-title").textContent = `Clusters under ${layer.label.toLowerCase()}`;
  $("#sp-clusters-sub").textContent = summary.length > 1 ? "Who is in each group and how its designs score (validation). Click a card to highlight it on the map." : "This embedding shows no clusters of useful size in this scope.";
  const host = clear($("#sp-clusters"));
  if (summary.length <= 1) return;
  summary.forEach(c => {
    const card = el("button", null, "mini");
    const key = `Cluster ${c.cluster + 1}`;
    card.setAttribute("aria-pressed", String(spState.color === "cluster" && spState.highlight === key));
    const head = el("div", null, "mini-head");
    head.append(el("span", key), el("span", `${c.size} distinct · ${c.designs} designs`));
    card.append(head);
    const who = c.designers.map(([d, n]) => `${designerShort(d)} ${n}`).join(" · ") || "Seeds only";
    card.append(el("strong", who));
    const facts = [c.meanValidation != null ? `mean validation ${fmt(c.meanValidation)}` : null, c.selected ? `${c.selected} selected design${c.selected > 1 ? "s" : ""}` : null,
      c.seeds.length ? `seeds: ${c.seeds.map(s => SHORT_REF[s] || s.replace("Dynamic Assignment of Roles", "Dynamic roles").replace("Step-back Abstraction", "Step-back")).join(", ")}` : null].filter(Boolean).join(" · ");
    card.append(el("div", facts, "small muted"));
    const bars = el("div");
    bars.style.marginTop = "8px";
    Object.entries(c.traits || {}).forEach(([trait, share]) => {
      if (!share) return;
      const line = el("div", null, "small");
      line.style.display = "grid"; line.style.gridTemplateColumns = "110px 1fr 34px"; line.style.gap = "6px"; line.style.alignItems = "center";
      const track = el("div"); track.style.height = "6px"; track.style.background = "var(--cp-surface-soft)"; track.style.borderRadius = "3px";
      const fill = el("div"); fill.style.height = "6px"; fill.style.width = `${share * 100}%`; fill.style.background = "var(--cp-accent)"; fill.style.borderRadius = "3px";
      track.append(fill);
      line.append(el("span", TRAIT_LABEL[trait], "muted"), track, el("span", `${Math.round(share * 100)}%`, "muted"));
      bars.append(line);
    });
    card.append(bars);
    card.addEventListener("click", () => {
      spState.color = "cluster"; $("#sp-color").value = "cluster";
      spState.highlight = spState.highlight === key ? null : key;
      renderSpaceMap(); renderSpaceClusters();
      $("#sp-map").scrollIntoView({behavior: "smooth", block: "center"});
    });
    host.append(card);
  });
}
function renderSpaceMantel() {
  const scope = spState.scope, m = SPACE.mantel[scope];
  const host = $("#sp-mantel");
  if (!m) { clear(host).append(el("p", "No agreement matrix for this scope.", "empty")); return; }
  $("#sp-mantel-sub").textContent = m.layers.includes("behaviour")
    ? "Spearman correlation between the pairwise distances of two embeddings (Mantel), generated designs only. The bottom row asks whether designs that look alike also fail on the same questions."
    : "Spearman correlation between the pairwise distances of two embeddings (Mantel), generated designs only. Behaviour is compared within one experiment; pick one to see it.";
  const n = m.layers.length;
  const cell = Math.min(46, (Math.max(host.clientWidth, 360) - 110) / n);
  const {svg} = chart(host, 30 + n * cell + 70, 360);
  const shade = d3.scaleLinear().domain([0, 1]).range([color("surface-soft"), color("accent")]).interpolate(d3.interpolateRgb).clamp(true);
  m.layers.forEach((layer, i) => {
    text(svg, 104, 30 + i * cell + cell / 2 + 4, SP_LAYER_SHORT[layer], layer === "behaviour" ? "chart-label accent-label" : "chart-label", "end");
    svg.append("text").attr("transform", `translate(${110 + i * cell + cell / 2},${30 + n * cell + 8}) rotate(40)`).attr("class", "muted-label").text(SP_LAYER_SHORT[layer]);
    m.layers.forEach((other, j) => {
      const value = m.rho[i][j];
      const g = svg.append("g").datum({a: layer, b: other, value});
      g.append("rect").attr("x", 110 + j * cell).attr("y", 30 + i * cell).attr("width", cell - 2).attr("height", cell - 2).attr("rx", 3)
        .attr("fill", value == null ? "var(--cp-bg-elevated)" : shade(Math.max(0, value)))
        .attr("stroke", layer === "behaviour" || other === "behaviour" ? "var(--cp-accent)" : "none").attr("stroke-width", .6);
      if (value != null) text(g, 110 + j * cell + cell / 2 - 1, 30 + i * cell + cell / 2 + 3, value.toFixed(2), "chart-label", "middle").style("fill", foregroundFor(shade(Math.max(0, value)))).style("font-size", "10px");
      if (value != null) interactive(g, d => `${SP_LAYER_SHORT[d.a]} vs ${SP_LAYER_SHORT[d.b]}: Mantel ρ = ${d.value}`);
    });
  });
}
function renderSpaceStatic() {
  // Fingerprints: all tasks (designer, task) and Copilot Luna (designer across replicates).
  {
    const groups = [["all", "designerCross", "designerCrossNull", "Designer, across tasks"], ["all", "experimentCross", "experimentCrossNull", "Task, across designers"],
      ["copilot-luna", "designerCross", "designerCrossNull", "Designer, across Copilot replicates"],
      ["xover-drop", "designerCross", "designerCrossNull", "Designer, across crossover runs (both workers)"]];
    const rows = [];
    groups.forEach(([scope, key, nullKey, label]) => {
      const fp = SPACE.fingerprints[scope] || {};
      SPACE.layers.forEach(layer => {
        const v = fp[layer.id];
        if (v && v[key] != null) rows.push({group: label, layer: layer.id, observed: v[key], null: v[nullKey]});
      });
    });
    const groupsSeen = [...new Set(rows.map(r => r.group))];
    const {svg, width} = chart("#sp-fingerprint", 30 + rows.length * 20 + groupsSeen.length * 34 + 30, 360);
    const x = d3.scaleLinear().domain([0, 1]).range([120, width - 20]);
    let yy = 10, current = null;
    const bottom = 30 + rows.length * 20 + groupsSeen.length * 34 - 20;
    xGrid(svg, x, bottom, 6, 5);
    rows.forEach(r => {
      if (r.group !== current) { current = r.group; yy += current === groupsSeen[0] ? 16 : 28; text(svg, 0, yy, r.group.toUpperCase(), "group-label"); yy += 6; }
      yy += 20;
      const g = svg.append("g").datum(r);
      text(g, 110, yy + 4, SP_LAYER_SHORT[r.layer], "chart-label", "end");
      g.append("line").attr("x1", x(r.null)).attr("x2", x(r.observed)).attr("y1", yy).attr("y2", yy).attr("stroke", "var(--cp-accent)").attr("stroke-width", 2);
      g.append("circle").attr("cx", x(r.null)).attr("cy", yy).attr("r", 4.5).attr("fill", "var(--cp-surface)").attr("stroke", "var(--cp-text-muted)").attr("stroke-width", 1.5);
      g.append("circle").attr("cx", x(r.observed)).attr("cy", yy).attr("r", 4.5).attr("fill", "var(--cp-accent)");
      interactive(g, d => `${d.group} · ${SP_LAYER_SHORT[d.layer]}\nCorrect from other runs: ${Math.round(d.observed * 100)}% (null ${Math.round(d.null * 100)}%)`);
    });
    bottomAxis(svg, x, bottom, 5, d3.format(".0%"));
  }
  // Near-copies per designer.
  {
    const rows = SPACE.dynamics.designers.filter(r => r.designer !== "random").sort((a, b) => (a.experiment > b.experiment) - (a.experiment < b.experiment) || byDesigner(a, b));
    const exps = [...new Set(rows.map(r => r.experiment))];
    const {svg, width} = chart("#sp-dups", 20 + rows.length * 18 + exps.length * 20 + 30, 360);
    const x = d3.scaleLinear().domain([0, 1]).range([150, width - 40]);
    let yy = 6, current = null;
    rows.forEach(r => {
      if (r.experiment !== current) { current = r.experiment; yy += 16; text(svg, 0, yy, (SP_EXPERIMENT_SHORT[r.experiment] || r.experiment).toUpperCase(), "group-label"); yy += 4; }
      yy += 18;
      const g = svg.append("g").datum(r);
      text(g, 140, yy + 4, designerShort(r.designer), "chart-label", "end");
      const parts = [["duplicates", "danger"], ["promptOnly", "warning"]];
      let start = 0;
      parts.forEach(([key, fill]) => {
        const share = r[key] / r.n;
        g.append("rect").attr("x", x(start)).attr("y", yy - 6).attr("width", Math.max(0, x(start + share) - x(start))).attr("height", 12).attr("fill", `var(--cp-${fill})`).attr("opacity", .85);
        start += share;
      });
      g.append("rect").attr("x", x(start)).attr("y", yy - 6).attr("width", Math.max(0, x(1) - x(start))).attr("height", 12).attr("fill", "var(--cp-border-strong)").attr("opacity", .35);
      text(g, width - 2, yy + 4, `${r.duplicates + r.promptOnly}/${r.n}`, "muted-label", "end");
      interactive(g, d => `${designerName(d.designer)} · ${SP_EXPERIMENT_SHORT[d.experiment]}\n${d.duplicates} near-identical, ${d.promptOnly} prompt-only edits of ${d.n} designs\nMedian novelty ${d.medianNovelty}${d.dupDelta != null ? ` · near-identical vs parent: median gap ${d.dupDelta} points` : ""}`);
    });
    bottomAxis(svg, x, yy + 14, 5, d3.format(".0%"));
    const cost = SPACE.dynamics.cost;
    makeTable("#sp-cost", ["Experiment", "Validation worker calls", "On near-identical designs", "On prompt-only edits"],
      Object.entries(cost).map(([e, c]) => [SP_EXPERIMENT_SHORT[e] || e, d3.format(",")(c.total), `${Math.round(100 * c.duplicate / c.total)}%`, `${Math.round(100 * c.promptOnly / c.total)}%`]),
      {caption: "Share of each experiment's validation worker calls (designer runs; random-recombination controls excluded)."});
  }
  // Ruggedness.
  {
    const rows = Object.entries(SPACE.dynamics.rugged).filter(([, v]) => v.near != null);
    const {svg, width} = chart("#sp-rugged", 30 + rows.length * 30 + 30, 360);
    const x = d3.scaleLinear().domain([0, d3.max(rows, ([, v]) => Math.max(v.near, v.random)) * 1.15]).nice().range([130, width - 110]);
    const bottom = 20 + rows.length * 30;
    xGrid(svg, x, bottom, 6, 5);
    rows.forEach(([e, v], i) => {
      const yy = 24 + i * 30, g = svg.append("g").datum({e, v});
      text(g, 120, yy + 4, SP_EXPERIMENT_SHORT[e] || e, "chart-label", "end");
      g.append("line").attr("x1", x(v.random)).attr("x2", x(v.near)).attr("y1", yy).attr("y2", yy).attr("stroke", "var(--cp-border-strong)").attr("stroke-width", 2);
      g.append("circle").attr("cx", x(v.random)).attr("cy", yy).attr("r", 5).attr("fill", "var(--cp-surface)").attr("stroke", "var(--cp-text-muted)").attr("stroke-width", 1.5);
      g.append("circle").attr("cx", x(v.near)).attr("cy", yy).attr("r", 5).attr("fill", "var(--cp-accent)");
      text(g, width - 2, yy + 4, `${Math.round(v.nearOver10 * 100)}% move >10 pts (n=${v.nNear})`, "muted-label", "end");
      interactive(g, d => `${SP_EXPERIMENT_SHORT[d.e]}\nNear-identical or prompt-only child vs parent: median gap ${d.v.near} points (${d.v.nNear} pairs)\nRandom pair from the same run: ${d.v.random} points`);
    });
    bottomAxis(svg, x, bottom, 5);
    text(svg, (130 + width - 110) / 2, bottom + 28, "Median absolute validation gap (points; DROP in F1)", "muted-label", "middle");
  }
  // Surrogate heatmap.
  {
    const s = SPACE.dynamics.surrogate;
    const exps = Object.keys(s).filter(e => SP_EXPERIMENT_SHORT[e]);
    const cols = [...SPACE.layers.filter(l => l.id !== "behaviour" && s[exps[0]]?.[l.id]).map(l => l.id), "running mean"];
    const host = $("#sp-surrogate");
    const cellW = Math.min(64, (Math.max(host.clientWidth, 380) - 160) / cols.length);
    const {svg} = chart(host, 40 + exps.length * 30 + 60, 380);
    const shade = d3.scaleLinear().domain([0, 0.4]).range([color("surface-soft"), color("accent")]).interpolate(d3.interpolateRgb).clamp(true);
    cols.forEach((c, j) => svg.append("text").attr("transform", `translate(${118 + j * cellW + cellW / 2},${36 + exps.length * 30 + 6}) rotate(40)`).attr("class", "muted-label").text(SP_LAYER_SHORT[c] || "Running mean"));
    exps.forEach((e, i) => {
      text(svg, 112, 30 + i * 30 + 18, SP_EXPERIMENT_SHORT[e], "chart-label", "end");
      cols.forEach((c, j) => {
        const v = s[e][c];
        const g = svg.append("g").datum({e, c, v});
        g.append("rect").attr("x", 118 + j * cellW).attr("y", 30 + i * 30).attr("width", cellW - 2).attr("height", 28).attr("rx", 3)
          .attr("fill", v?.rho == null ? "var(--cp-bg-elevated)" : shade(Math.max(0, v.rho)));
        if (v?.rho != null) text(g, 118 + j * cellW + cellW / 2 - 1, 30 + i * 30 + 18, v.rho.toFixed(2), "chart-label", "middle").style("font-size", "10px").style("fill", foregroundFor(shade(Math.max(0, v.rho))));
        interactive(g, d => `${SP_EXPERIMENT_SHORT[d.e]} · ${SP_LAYER_SHORT[d.c] || "running mean"}\nWithin-run rank correlation ${d.v?.rho}\nReject if predicted below the run's median so far: rejects ${Math.round((d.v?.rejectRate || 0) * 100)}% of designs, loses ${Math.round((d.v?.topLoss || 0) * 100)}% of the run's top-quartile designs and ${d.v?.selectedLost} selected design(s) over ${d.v?.runs} runs`);
      });
    });
    const enrich = exps.map(e => {
      const v = s[e].code || s[e].tokens;
      return v && v.topLoss ? `${SP_EXPERIMENT_SHORT[e]} ${(v.rejectRate / v.topLoss).toFixed(1)}×` : null;
    }).filter(Boolean).join(" · ");
    $("#sp-surrogate-note").textContent = `As a screen (reject designs predicted below the run's median so far, neural code layer), the share of designs rejected divided by the share of top-quartile designs lost — 1× is a coin flip: ${enrich}. Hover a cell for details.`;
  }
  renderSpaceInsights();
  renderSpaceMethods();
}
function renderSpaceInsights() {
  const m = SPACE.mantel, fp = SPACE.fingerprints.all, dyn = SPACE.dynamics;
  const rho = (scope, a, b) => { const x = m[scope]; if (!x) return null; const i = x.layers.indexOf(a), j = x.layers.indexOf(b); return i < 0 || j < 0 ? null : x.rho[i][j]; };
  const behaviourRange = scopes => {
    const values = scopes.flatMap(s => ["structural", "tree", "tokens", "code"].map(l => rho(s, l, "behaviour"))).filter(v => v != null);
    return `${d3.min(values).toFixed(2)}–${d3.max(values).toFixed(2)}`;
  };
  const cost = dyn.cost;
  const share = e => Math.round(100 * (cost[e].duplicate + cost[e].promptOnly) / cost[e].total);
  const partitioned = (e, layer) => SPACE.clusters[e]?.[layer]?.k > 1 ? SPACE.clusters[e][layer].nmiDesigner : null;
  const graphNmi = ["mmlu", "mgsm", "drop", "arc"].map(e => partitioned(e, "graph")).filter(v => v != null);
  const textNmi = ["mmlu", "mgsm", "drop", "arc"].map(e => partitioned(e, "tokens")).filter(v => v != null);
  const novelty = dyn.noveltyVsScore;
  const s = dyn.surrogate;
  const surrogateRho = Object.entries(s).filter(([e]) => SP_EXPERIMENT_SHORT[e]).map(([, v]) => v.code?.rho).filter(v => v != null);
  const items = [
    ["FINDING", "Designs cluster, and the clusters are designers.", `Within each experiment the clusters line up with the designer (NMI up to ${d3.max(textNmi).toFixed(2)} for tokens). Excluding a design's own run, its nearest neighbours still name the designer ${Math.round(fp.code.designerCross * 100)}% of the time across tasks (null ${Math.round(fp.code.designerCrossNull * 100)}%); writing style is the strongest tell (rationale ${Math.round(fp.rationale.designerCross * 100)}%).`],
    ...(SPACE.designerWorker?.layers?.code ? [(() => {
      const dw = SPACE.designerWorker, t = l => ({d: dw.layers[l].shares.designer + dw.layers[l].shares.both, w: dw.layers[l].shares.worker + dw.layers[l].shares.both});
      const c = t("code"), b = dw.layers.behaviour ? t("behaviour") : null, e = Math.round((dw.expected.designer + dw.expected.both) * 100);
      return ["FINDING", "Designers do not tailor designs to the worker.", `In the DROP-hard crossover (Haiku and Sonnet each designing for Luna and for Sonnet), ${Math.round(c.d * 100)}% of a design's nearest other-run neighbours under the neural code embedding share its designer and ${Math.round(c.w * 100)}% its worker (${e}% expected for each).${b ? ` Behaviour is the reverse: ${Math.round(b.w * 100)}% share the worker.` : ""} Style comes from the designer; what fails comes from the worker.`];
    })()] : []),
    ["FINDING", "Wording diverges; wiring converges.", `The dataflow-graph view has the weakest designer signal (cluster NMI ${d3.min(graphNmi).toFixed(2)}–${d3.max(graphNmi).toFixed(2)} vs ${d3.min(textNmi).toFixed(2)}–${d3.max(textNmi).toFixed(2)} for tokens) and usually one dominant topology. Designers mostly differ in what they write, not in how they wire agents.`],
    ["FINDING", "Looking alike rarely means failing alike.", `Code distance tracks error-set distance weakly on MMLU, MGSM and Mistral DROP (Mantel ρ ${behaviourRange(["mmlu", "mgsm", "drop"])}), strongly on ARC (${behaviourRange(["arc"])}) where mechanisms differ (gpt-oss-120b's program-search designs form their own behaviour island), and on Copilot Haiku DROP mainly through wording (prompts ${rho("copilot-haiku", "prompts", "behaviour")?.toFixed(2)}, structure ${rho("copilot-haiku", "structural", "behaviour")?.toFixed(2)}): the answer-format story again.`],
    ["FINDING", "The landscape is rugged.", `A near-identical or prompt-only child differs from its parent by a median ${dyn.rugged.mmlu.near} points on MMLU and ${dyn.rugged.drop.near} F1 on DROP — about as much as two random designs from the same run (${dyn.rugged.mmlu.random}, ${dyn.rugged.drop.random}). One 24-line edit took a gpt-oss-120b MGSM design from 85.9% to 24.2%.`],
    ["ACTIONABLE", "Gate proposals by similarity before evaluating.", `Near-identical designs and prompt-only edits took ${share("mmlu")}% of MMLU, ${share("mgsm")}% of MGSM and ${share("drop")}% of DROP validation calls, and ${share("copilot-haiku")}% for Copilot Haiku. A pq-gram + token check (no neural model) can flag them at proposal time: reject, or tell the designer to change the structure.`],
    ["ACTIONABLE", "Do not let similarity replace evaluation.", `A nearest-neighbour surrogate ranks new designs only weakly (within-run ρ ${d3.min(surrogateRho).toFixed(2)}–${d3.max(surrogateRho).toFixed(2)} with the neural code layer). Use it, at most, to order the evaluation queue; catch broken designs with a cheap smoke test (a few questions), since the most damaging change, answer-before-reasoning field order, is invisible to every code embedding.`],
    ["ACTIONABLE", "Buy diversity by mixing designers, not by more generations.", `Each designer stays in its own region, and novelty is not rewarded on average (within-run novelty vs validation ρ: ${Object.entries(novelty).map(([e, v]) => `${SP_EXPERIMENT_SHORT[e]} ${v > 0 ? "+" : ""}${v.toFixed(2)}`).join(", ")}). Seeding archives from several designers, or rotating designers, covers more of the space than a longer run with one.`],
    ["ACTIONABLE", "Pick ensembles by behaviour, not by code.", "Since code distance barely predicts which questions fail on MMLU, MGSM and DROP, complementary agents for routing or voting should be chosen from the behaviour view (disjoint error sets), as the seed-union ceilings suggest."],
  ];
  const host = clear($("#sp-insights"));
  items.forEach(([q, h, p]) => {
    const item = el("div", null, "insight");
    item.append(el("span", q, "q"), el("h3", h), el("p", p));
    host.append(item);
  });
}
function renderSpaceMethods() {
  const avg = (layer, scopes) => {
    const values = scopes.map(s => { const x = SPACE.mantel[s]; if (!x) return null; const i = x.layers.indexOf(layer), j = x.layers.indexOf("behaviour"); return i < 0 || j < 0 ? null : x.rho[i][j]; }).filter(v => v != null);
    return values.length ? d3.mean(values).toFixed(2) : "–";
  };
  const scopes = ["mmlu", "mgsm", "drop", "arc", "copilot-haiku", "copilot-luna"];
  const fp = SPACE.fingerprints.all;
  const rows = [
    ["Rule-based features", "Hand-chosen counts and flags (agents, calls, loops, routing, voting, field order), z-scored", "Interpretable axes; robust to renaming", "Wording, prompts, anything not on the list", "Instant", "structural"],
    ["Tree (AST pq-grams)", "Syntax tree with names alpha-renamed and strings blanked; bag of pq-grams ≈ tree edit distance", `Code organisation; ρ = ${SPACE.teds.rho} with exact Zhang–Shasha distance on ${SPACE.teds.pairs} pairs`, "Prompts and field names (blanked)", "Fast (sparse)", "tree"],
    ["Graph (Weisfeiler–Lehman)", "Static dataflow diagram; WL subtree features over agent kinds, ops, edges, loops", "Topology: who feeds whom, voting, refinement loops", "Prompts; runtime branches actually taken", "Fast", "graph"],
    ["Lexical (TF-IDF)", "Identifiers and words in the raw code, prompts included", "Near-duplicates and wording; a strong cheap baseline", "Paraphrases with different words", "Instant", "tokens"],
    ["Neural: prompts", "Each instruction and role string, all-MiniLM-L6-v2 (the project's held-out model)", "What the agents are told to do, paraphrase-robust", "Control flow", "Seconds (local)", "prompts"],
    ["Neural: whole code", "forward() source, gte-modernbert-base (8k context)", "Holistic code + prompt semantics", "Opaque; long designs compressed into one vector", "~1 min on a laptop GPU", "code"],
    ["Neural: rationale", "The designer's written thought, all-MiniLM-L6-v2", "Designer writing style (best designer fingerprint)", "What the code actually does", "Seconds", "rationale"],
    ["Behaviour", "Which questions a design gets wrong (error-set Jaccard)", "Function, complementarity; ground truth for 'acts alike'", "Needs evaluations; noisy; within one experiment only", "Free once evaluated", "behaviour"],
  ];
  makeTable("#sp-methods", ["Family", "How", "Captures", "Blind to", "Cost", "Predicts behaviour (mean Mantel ρ)", "Designer from other runs"],
    rows.map(r => [r[0], r[1], r[2], r[3], r[4], r[5] === "behaviour" ? "—" : avg(r[5], scopes),
      fp[r[5]]?.designerCross != null ? `${Math.round(fp[r[5]].designerCross * 100)}% (null ${Math.round(fp[r[5]].designerCrossNull * 100)}%)` : "—"]));
  $("#sp-methods-note").textContent = "Also possible, not run here: graph neural networks trained on the diagrams (graph2vec, GIN) or contrastive code models fine-tuned so that behaviourally similar designs embed close together. Given ~1,000 designs and weak code–behaviour coupling, a supervised metric learned on behaviour would be the next step if the goal is prediction rather than description.";
}
