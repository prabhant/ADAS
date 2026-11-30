// ---- 08 Original ADAS -----------------------------------------------------------------
function foregroundFor(background) {
  const luminance = value => {
    const rgb = d3.rgb(value);
    const [r, g, b] = [rgb.r, rgb.g, rgb.b].map(channel => {
      const c = channel / 255;
      return c <= .04045 ? c / 12.92 : ((c + .055) / 1.055) ** 2.4;
    });
    return .2126 * r + .7152 * g + .0722 * b;
  };
  const base = luminance(background);
  const contrast = value => (Math.max(luminance(value), base) + .05) / (Math.min(luminance(value), base) + .05);
  return contrast(color("text")) >= contrast(color("accent-fg")) ? "var(--cp-text)" : "var(--cp-accent-fg)";
}
function originalWinner(domain) {
  return [...DATA.original[domain]].filter(d => !d.seed && d[state.originalSelection] != null)
    .sort((a, b) => b[state.originalSelection].estimate - a[state.originalSelection].estimate || Number(a.generation) - Number(b.generation))[0];
}
function renderOriginal() {
  if (!state.agent) state.agent = originalWinner(state.domain).id;
  renderOriginalSummary();
  renderArchive();
  renderTransfer();
  // Code, rationale and diagrams for these agents live in the packed atlas (shared with the design atlas).
  loadAtlas().then(() => { if (state.view === "original") renderAgentDetail(); }).catch(() => {});
}
function renderOriginalSummary() {
  const domains = ["arc", "drop", "gpqa", "mgsm", "mmlu"];
  const {svg, width} = chart("#original-summary", 300, 600);
  const x = d3.scaleLinear().domain([0, 100]).range([70, width - 220]);
  xGrid(svg, x, 262, 20);
  domains.forEach((domain, index) => {
    const winner = originalWinner(domain);
    const seed = d3.greatest(DATA.original[domain].filter(d => d.seed && d.test), d => d.test.estimate);
    const yy = 36 + index * 46, group = svg.append("g").datum({domain, winner, seed});
    text(group, 58, yy + 4, domain.toUpperCase(), "chart-label", "end");
    group.append("line").attr("x1", x(seed.test.estimate)).attr("x2", x(winner.test.estimate)).attr("y1", yy).attr("y2", yy).attr("stroke", "var(--cp-accent)").attr("stroke-width", 2);
    group.append("circle").attr("cx", x(seed.test.estimate)).attr("cy", yy).attr("r", 5).attr("fill", "var(--cp-surface)").attr("stroke", "var(--cp-text-muted)").attr("stroke-width", 1.5);
    group.append("circle").attr("cx", x(winner.test.estimate)).attr("cy", yy).attr("r", 5).attr("fill", "var(--cp-accent)");
    text(group, width - 6, yy - 3, `${fmt(seed.test.estimate)} → ${fmt(winner.test.estimate)} (${signed(winner.test.estimate - seed.test.estimate)} points)`, "chart-label", "end");
    text(group, width - 6, yy + 13, `Search generation ${winner.generation}`, "muted-label", "end");
    interactive(group, d => `${d.domain.toUpperCase()}\nSeed: ${d.seed.name}, ${fmt(d.seed.test.estimate)}\nSearch: ${d.winner.name}, ${fmt(d.winner.test.estimate)}`, d => {
      state.domain = d.domain; state.agent = d.winner.id;
      $("#archive-domain").value = d.domain; renderArchive();
      $("#archive-chart").scrollIntoView({behavior: "smooth", block: "center"});
    });
  });
  bottomAxis(svg, x, 262, 5);
  text(svg, (70 + width - 220) / 2, 294, "Stored test score", "muted-label", "middle");
  const note = clear($("#original-selection-note"));
  note.append(el("strong", state.originalSelection === "validation" ? "Validation-selected search winner. " : "Retrospective test oracle. "));
  note.append(document.createTextNode(state.originalSelection === "validation"
    ? "Highest stored validation score, earliest generation on ties, against the highest-test seed."
    : "Picks the searched design after seeing test scores: the archive's best observed result, not a deployable selection."));
}
function renderArchive() { renderArchiveChart(); renderAgentList(); renderAgentDetail(); }
function renderArchiveChart() {
  const rows = DATA.original[state.domain], metric = state.archiveMetric;
  const {svg, width} = chart("#archive-chart", 320, 560);
  const x = d3.scaleLinear().domain([-3, d3.max(rows.filter(d => !d.seed), d => Number(d.generation)) + 1]).range([50, width - 28]);
  const scores = rows.filter(d => d[metric]).map(d => d[metric].estimate);
  const y = d3.scaleLinear().domain([Math.max(0, d3.min(scores) - 8), Math.min(100, d3.max(scores) + 8)]).nice().range([262, 30]);
  yGrid(svg, y, 50, width - 28, 5);
  leftAxis(svg, y, 50, 5);
  const ticks = [0, 5, 10, 15, 20, 25, 30].filter(d => d <= x.domain()[1]);
  svg.append("g").attr("class", "axis").attr("transform", "translate(0,262)").call(d3.axisBottom(x).tickValues(ticks).tickFormat(d => d === 0 ? "Seeds" : d).tickSize(4).tickPadding(7));
  const searched = rows.filter(d => !d.seed && d[metric]).sort((a, b) => Number(a.generation) - Number(b.generation));
  let running = -Infinity;
  const envelope = searched.map(row => ({generation: Number(row.generation), value: (running = Math.max(running, row[metric].estimate))}));
  svg.append("path").datum(envelope).attr("d", d3.line().x(d => x(d.generation)).y(d => y(d.value)).curve(d3.curveStepAfter))
    .attr("fill", "none").attr("stroke", "var(--cp-accent)").attr("stroke-dasharray", "5 5").attr("opacity", .55);
  const seeds = rows.filter(d => d.seed);
  rows.filter(d => d[metric]).forEach(row => {
    const xx = row.seed ? x(-1.6 + seeds.indexOf(row) * .37) : x(Number(row.generation));
    const circle = svg.append("circle").datum(row).attr("cx", xx).attr("cy", y(row[metric].estimate)).attr("r", row.id === state.agent ? 7 : 4)
      .attr("fill", row.seed ? "var(--cp-surface)" : "var(--cp-accent)").attr("stroke", row.seed ? "var(--cp-text-muted)" : row.id === state.agent ? "var(--cp-text)" : "var(--cp-accent)")
      .attr("stroke-width", row.id === state.agent ? 2 : 1.3).attr("opacity", row.seed ? 1 : .8);
    interactive(circle, d => `${d.name}\n${d.seed ? "Hand-designed seed" : `Generation ${d.generation}`}\nValidation ${pct(d.validation?.estimate)} · test ${pct(d.test?.estimate)}`, d => { state.agent = d.id; renderArchive(); });
  });
  text(svg, 50, 14, `${state.domain.toUpperCase()} · ${metric} ${state.domain === "drop" ? "F1 × 100" : "accuracy (%)"}`, "chart-label");
  text(svg, (width + 22) / 2, 304, "Stored generation", "muted-label", "middle");
}
function renderAgentList() {
  const rows = DATA.original[state.domain].filter(r => r.name.toLowerCase().includes(state.agentQuery.toLowerCase()))
    .sort((a, b) => (a.seed ? -1 : Number(a.generation)) - (b.seed ? -1 : Number(b.generation)));
  const host = clear($("#agent-list"));
  $("#archive-count").textContent = `${rows.length} / ${DATA.original[state.domain].length} stored agents`;
  rows.forEach(row => {
    const button = el("button", null, "design-row");
    button.setAttribute("aria-pressed", String(row.id === state.agent));
    const label = el("span", row.name);
    label.append(el("small", row.seed ? "Hand-designed seed" : `Search generation ${row.generation}`));
    button.append(label, el("span", `val ${pct(row.validation?.estimate)}`, "num"), el("span", `test ${pct(row.test?.estimate)}`, "num"));
    button.addEventListener("click", () => { state.agent = row.id; renderArchive(); });
    host.append(button);
  });
}
function renderAgentDetail() {
  const row = DATA.original[state.domain].find(d => d.id === state.agent);
  const host = clear($("#agent-detail"));
  if (!row) { host.append(el("p", "Select an agent.", "empty")); return; }
  host.append(el("div", `${state.domain.toUpperCase()} · ${row.seed ? "HAND-DESIGNED SEED" : `GENERATION ${row.generation}`} · GPT-3.5`, "eyebrow"), el("h3", row.name));
  const strip = el("div", null, "score-strip");
  [["Validation", row.validation], ["Test", row.test]].forEach(([label, value]) => {
    const item = el("div");
    item.append(el("strong", pct(value?.estimate)), el("span", label));
    if (value && state.domain !== "drop") item.append(el("div", `95%: ${fmt(value.low)}–${fmt(value.high)}`, "small muted"));
    strip.append(item);
  });
  host.append(strip);
  const diagram = el("div");
  diagram.style.margin = "8px 0";
  host.append(diagram);
  const graph = ATLAS?.graphs?.[row.hash];
  if (graph) {
    drawDiagram(diagram, graph, {label: `Diagram of ${row.name}`});
    traitChips(graph.flags, host, state.domain === "arc" ? "original-arc" : state.domain);
  } else diagram.append(el("p", "Unpacking the diagram…", "loading"));
  const rationale = el("details"), code = el("details");
  rationale.append(el("summary", "Rationale"));
  code.append(el("summary", "Python code (displayed, never executed)"));
  const fill = async () => {
    try {
      const entry = (await unpack("code-data"))[row.hash] || {};
      if (!rationale.querySelector(".rationale")) rationale.append(el("div", entry.thought || "No rationale stored.", "rationale"));
      if (!code.querySelector("pre")) code.append(el("pre", entry.code || "Code not found."));
    } catch (error) {
      code.append(el("p", `Could not unpack code: ${error.message}`, "empty"));
    }
  };
  rationale.addEventListener("toggle", fill, {once: true});
  code.addEventListener("toggle", fill, {once: true});
  host.append(rationale, code, el("p", `Source: ${row.source}`, "footnote mono"));
}
const transferTargets = [["MGSM", "test_fitness"], ["GSM8K", "test_fitness_gsm8k"], ["SVAMP", "test_fitness_SVAMP"], ["ASDiv", "test_fitness_Asdiv"],
  ["GSM-Hard", "test_fitness_GSMHARD"], ["DROP", "test_fitness_DROP"], ["MMLU", "test_fitness_MMLU"], ["GPQA", "test_fitness_GPQA"]];
function renderTransfer() {
  const rows = DATA.transfer, delta = state.transferMode === "delta", baseline = rows.find(d => d.name === "Chain-of-Thought");
  const {svg, width} = chart("#transfer-chart", 430, 820);
  const left = 250, cellWidth = (width - left - 10) / transferTargets.length;
  const pattern = svg.append("defs").append("pattern").attr("id", "missing-hatch").attr("width", 6).attr("height", 6).attr("patternUnits", "userSpaceOnUse");
  pattern.append("rect").attr("width", 6).attr("height", 6).attr("fill", "var(--cp-surface-soft)");
  pattern.append("path").attr("d", "M0,6L6,0").attr("stroke", "var(--cp-border)");
  const values = rows.flatMap(row => transferTargets.map(([, key]) => row.scores[key] && (!delta || baseline.scores[key])
    ? row.scores[key].estimate - (delta ? baseline.scores[key].estimate : 0) : null)).filter(d => d != null);
  const extent = Math.max(Math.abs(d3.min(values)), Math.abs(d3.max(values)), 1);
  const scale = delta ? d3.scaleLinear().domain([-extent, 0, extent]).range([color("text-muted"), color("surface"), color("accent")])
    : d3.scaleLinear().domain([0, 100]).range([color("surface"), color("accent")]);
  transferTargets.forEach(([label], i) => text(svg, left + (i + .5) * cellWidth, 20, label, "muted-label", "middle"));
  rows.forEach((row, index) => {
    const yy = 34 + index * 37;
    text(svg, left - 12, yy + 21, `${row.seed ? "" : "↗ "}${row.name}`, "chart-label", "end");
    transferTargets.forEach(([target, key], col) => {
      const score = row.scores[key], base = baseline.scores[key];
      const value = score && (!delta || base) ? score.estimate - (delta ? base.estimate : 0) : null;
      const group = svg.append("g").datum({row, target, score, value});
      group.append("rect").attr("x", left + col * cellWidth).attr("y", yy).attr("width", cellWidth - 4).attr("height", 32).attr("rx", 4)
        .attr("fill", value == null ? "url(#missing-hatch)" : scale(value)).attr("stroke", "var(--cp-border)").attr("stroke-width", .5);
      const label = text(group, left + (col + .5) * cellWidth - 2, yy + 21, value == null ? "—" : delta ? signed(value) : fmt(value), "chart-label", "middle");
      if (value != null) label.style("fill", foregroundFor(scale(value)));
      interactive(group, d => `${d.row.name}\n${d.target}: ${d.score ? fmt(d.score.estimate) : "not stored"}${delta && d.value != null ? `\n${signed(d.value)} vs CoT` : ""}`);
    });
  });
}

// ---- 09 Evidence --------------------------------------------------------------------------
function renderEvidence() {
  const snapshot = clear($("#evidence-snapshot"));
  [["Written findings (findings.md)", "through 2026-10-30 (ARC panel)"], ["Run log (RUNLOG.md)", "through 2026-11-27 (crossover merged)"],
    ["Copilot findings / Luna report", "2026-11-27 / 2026-11-24"], ["Crossover findings", "2026-11-26 · 16 searches recomputed and checked against the written tables"],
    ["Study assessment (seven questions)", "2026-11-26, updated 2026-11-27"], ["Latest data commit", DATA.meta.dataCommit],
    ["DROP panel (batch 14)", "Run log + archives; not yet in findings.md"], ["Batch 15 controls", "A, A2, B reported · C (stock designer) still unconfirmed"],
    ["Runtime call logs", "Not kept: diagrams are static"],
    ["Similarity embeddings", "Local models: gte-modernbert-base, all-MiniLM-L6-v2"], ["Page built", DATA.meta.built]].forEach(([label, value]) => {
    const pair = el("div", null, "stat-pair");
    pair.append(el("span", label), el("strong", value));
    snapshot.append(pair);
  });
  const questions = [
    ["Q7", "What do the agents look like?", "Answered descriptively", "Every searched design is drawn from code. Ensembles, critique and debate dominate; designers also write answer-format rules (Copilot), ARC program searches (gpt-oss-120b) and answer-first field orders that silently break."],
    ["Q8", "Does designer size change design character?", "Descriptive, size effect unresolved", "Designers carry a style you can recognise from their code even in another task (Design space tab), mostly in wording rather than agent wiring. In the crossover, Haiku and Sonnet write the same kind of design whichever worker will run it. Cost and habits are signatures too (Nemotron-Super ~35 calls on both tasks; Nano and gpt-oss-20b answer first)."],
    ["Q9", "What predicts performance?", "Partly", "Validation predicts test (Spearman 0.64 MMLU, 0.93 MGSM, 0.85 DROP, 0.81 ARC recomputed). Field order and answer format predict strongly; cost buys little."],
    ["Q1", "Does scaffolding still pay with internal reasoning?", "Only with headroom", "Native reasoning matches or beats every scaffold on stock ARC and MGSM. With headroom it pays: on ARC-hard v2 every search beats one call of GPT-6 Luna by 11–20 points, and on DROP-hard Sonnet designing for itself beats format-CoT by 6–7 F1."],
    ["Q2", "Where is the cost crossover?", "Partly (DROP, hosted)", "Stock DROP: a small model told the answer format is the cheapest point on the front. DROP-hard: GPT-6 Luna's best design (0.06 credits) stays below one call of Sonnet with format-CoT (0.54); Sonnet's own designs win at 2.7–5.3 credits. No matched-spend front on vLLM yet."],
    ["Q3", "Does the search know when to stop?", "Not answered", "No cost-penalised search has been run; spending was never penalised, as in ADAS."],
    ["Q4", "Substitute or complement?", "Partly", "Copilot: worker effort changes CoT, format-CoT and designs by under a point (Luna CoT +3.1). vLLM: native reasoning substitutes for scaffolds on ARC and MGSM."],
    ["Q5", "Which direction does a design transfer?", "Partly (Copilot)", "Designs keep their lead over hand-designed agents on new workers but fall 3–15 points behind the one-line format control. Modern cross-worker transfer on vLLM not run."],
    ["Q6", "What actually breaks?", "Answered descriptively", "Syntax and output caps, context overflow, answer-first fields, parsing fallbacks, test timeouts, 4k truncation of reasoning workers, hosted-model format quirks, and a merge that would have broken every job."],
  ];
  const grid = clear($("#question-grid"));
  questions.forEach(([id, title, status, body]) => {
    const card = el("article", null, "card question-card");
    card.append(el("div", id, "question-id"), el("h3", title), el("span", status, "tag"), el("p", body));
    sourceButton(card, `questions.${id}`, "The question");
    grid.append(card);
  });
  const files = clear($("#source-files"));
  Object.keys(DATA.sources).forEach(name => fileButton(files, name, 1, 1, name));
}
