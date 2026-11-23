// ---- 02 Search panels ----------------------------------------------------------------
const PANEL_TEXT = {
  mmlu: {
    title: "MMLU · Mistral-7B worker: a robust null",
    subtitle: "Eight designers, 30 generations each, 128 validation / 800 test questions. References are the seed agents re-run in the same cell.",
    notice: "<strong>Protocol.</strong> Worker answers through JSON (stock ADAS). Mistral-7B's CoT baseline is 47.2% (128 × 5); 27% of its answers had no extractable letter, so format compliance is part of the gap. Broken = validation below 30% (chance 25%).",
    insights: [
      ["SELECTION NOISE", "The best of 30 noisy designs looks good on 128 questions.", "Best validation scores of 63–68% are what picking the best of 30 equal designs gives by chance (simulated median 64.1%)."],
      ["WEAK SIGNAL IN THE ARCHIVE", "Some better designs exist; validation can't find them.", "12 of 240 designs are significantly above CoT-SC on test (≈6 expected by chance). Picking on test would gain up to +4.6."],
      ["RE-RUN NOISE", "Re-running one agent moves it as much as changing designer.", "A seed's score varies by up to 3 points across cells on the same 800 questions."],
    ],
  },
  mgsm: {
    title: "MGSM · Qwen3-30B-A3B worker: nothing above Debate",
    subtitle: "Eight designers (one self-design cell), 30 generations, 128 validation / 800 test questions. References re-run in the same cell.",
    notice: "<strong>Protocol.</strong> Worker answers through forced JSON with a 4,096-token cap; production CoT 78.8% (128 × 5). Control B shows that native reasoning lifts its CoT to Debate's level. Broken = validation below 50%.",
    insights: [
      ["THE BAR", "LLM Debate already solves ~91%.", "Some seed solves 94.2% of test questions; all 293 evaluated agents together leave 10 unsolved. Little room for any design."],
      ["WEAK BASELINE ILLUSION", "Three searches beat Self-Consistency.", "Qwen3.5-35B-A3B, Qwen3.5-27B and the self-design cell gain +2.2 to +2.9 over CoT-SC — by matching Debate, at 1.3–12× its tokens."],
      ["FIELD ORDER", "60 designs ask for the answer first.", "59 of them score below 50% on validation. Nemotron-Nano does it in every design, gpt-oss-20b in 28 of 30."],
    ],
  },
  drop: {
    title: "DROP · Mistral-7B worker: one small, real gain",
    subtitle: "Three designers, 30 generations, 128 validation / 800 test questions, one pass. References are seeds pooled over the three cells.",
    notice: "<strong>Protocol.</strong> Score is token F1. Mistral-7B's CoT baseline is 42.3 F1 (128 × 5). Every agent scores ~5 F1 lower on test than validation; Debate's 49.9 on validation was partly luck (40.5 on test). Broken = validation below 30 F1. This panel is not yet in findings.md; numbers come from the run log and the archives.",
    insights: [
      ["THE ONE GAIN", "Qwen3.5-27B: “Adaptive Type-Aware Debate”.", "Three typed experts debate for two rounds, then a synthesiser verifies by question type. +5.6 vs Debate, +2.7 [−0.2, +5.6] vs CoT-SC, at 7 calls per question."],
      ["NOT FORMAT, NOT CODE", "Controls A and A2 rule out two shortcuts.", "Format-CoT adds only +1.2 on Mistral; the design beats it by +5.0 [+1.5, +8.5]. With a stub worker, 0 of 90 designs score anything."],
      ["DESIGNER CHARACTER", "Same task, three styles.", "gpt-oss-120b writes extract → code → verify pipelines; its selected design spends 24 calls per question for no gain. Qwen3.5-35B-A3B's designs are cheap (≈5 calls) but 18 of 30 fall below 30 F1."],
    ],
  },
  arc: {
    title: "ARC · Phi-4 worker: the paper's effect, larger",
    subtitle: "Three designers, 25 generations, 20 validation / 60 test tasks, every task run 5 times. References are seeds pooled over the three cells; intervals resample tasks.",
    notice: "<strong>Protocol.</strong> Phi-4 has no reasoning mode and a 16k context — the setting closest to ADAS's GPT-3.5. Its CoT baseline is 9.0% (20 × 5). Seeds differ by up to 6 points between cells, hence pooling. These are public ARC training tasks (memorisation possible).",
    insights: [
      ["FIRST CLEAR GAIN", "Two designers beat every seed.", "Qwen3.5-35B-A3B (36.0%) and Qwen3.5-27B (30.3%) beat even the best seed chosen with hindsight. ADAS: GPT-3.5 8.0% → 13.7%."],
      ["TWO KINDS OF GAIN", "Better use of the worker vs the designer solving ARC.", "Qwen3.5-27B ranks worker-written programs by examples passed plus consensus. gpt-oss-120b wrote its own program search, answering 7 of 60 tasks without Phi-4."],
      ["SIMPLER THAN THE SEEDS", "Just ask for the grid.", "gpt-oss-120b's first design asks Phi-4 for the output grid in one call: 25.0%, above all code-writing seeds (n.s.) at ~⅛ of Self-Refine's tokens."],
    ],
  },
};
function renderPanels() {
  segmented("#panel-picker", "exp", state.panel, value => { state.panel = value; state.panelRef = null; state.panelSelected = null; renderPanels(); });
  const exp = state.panel, panel = DATA.panels[exp], copy = PANEL_TEXT[exp];
  $("#panel-title").textContent = copy.title;
  $("#panel-subtitle").textContent = copy.subtitle;
  $("#panel-notice").innerHTML = copy.notice;
  if (!state.panelRef) state.panelRef = panel.strongest;
  const select = clear($("#panel-reference"));
  panel.references.forEach(name => {
    const option = el("option", `${SHORT_REF[name] || name}${name === panel.strongest ? " (strongest)" : ""}`);
    option.value = name;
    select.append(option);
  });
  select.value = state.panelRef;
  select.onchange = () => { state.panelRef = select.value; renderPanelForest(); };
  const insights = clear($("#panel-insights"));
  copy.insights.forEach(([q, h, p]) => {
    const item = el("div", null, "insight");
    item.append(el("span", q, "q"), el("h3", h), el("p", p));
    insights.append(item);
  });
  sourceButton(insights, `${exp}Panel`, "Read the written panel");
  if (!state.panelSelected) state.panelSelected = [...panel.cells].sort((a, b) => (b.test ?? -1) - (a.test ?? -1))[0].designer;
  renderPanelForest();
  renderMultiples();
  renderPanelScatter();
  renderPanelCost();
  renderPanelTable();
}
function renderPanelCost() {
  const exp = state.panel, panel = DATA.panels[exp];
  const rows = panel.designs.filter(d => d.test != null && d.calls != null && (!d.seed || d.cell === panel.cells[0].cell));
  const unit = exp === "arc" ? "task" : "question";
  $("#panel-cost-sub").textContent = `Test score against worker calls per ${unit} (validation, log scale). Seeds shown once, from the first cell.`;
  const {svg, width, height} = chart("#panel-cost", 320, 340);
  const x = d3.scaleLog().domain([0.8, d3.max(rows, d => d.calls) * 1.3]).range([42, width - 12]).clamp(true);
  const y = d3.scaleLinear().domain(d3.extent(rows, d => d.test)).nice().range([height - 34, 10]);
  yGrid(svg, y, 42, width - 12, 5);
  leftAxis(svg, y, 42, 5);
  const ticks = [1, 2, 5, 10, 20, 50, 100].filter(t => t >= x.domain()[0] && t <= x.domain()[1]);
  svg.append("g").attr("class", "axis").attr("transform", `translate(0,${height - 34})`).call(d3.axisBottom(x).tickValues(ticks).tickFormat(d3.format("~g")).tickSize(4).tickPadding(7));
  const order = [...rows].sort((a, b) => (a.designer === state.panelSelected) - (b.designer === state.panelSelected));
  const points = svg.append("g").selectAll("circle").data(order).join("circle")
    .attr("cx", d => x(d.calls)).attr("cy", d => y(d.test)).attr("r", d => d.seed ? 5 : d.selected ? 6 : 3.4)
    .attr("fill", d => d.seed ? "var(--cp-surface)" : d.designer === state.panelSelected ? "var(--cp-accent)" : "var(--cp-border-strong)")
    .attr("opacity", d => d.seed || d.designer === state.panelSelected ? 1 : .5)
    .attr("stroke", d => d.seed ? "var(--cp-text-muted)" : d.selected ? "var(--cp-text)" : "none").attr("stroke-width", d => d.seed ? 1.5 : 2);
  interactive(points, d => `${d.seed ? "Seed: " : designerName(d.designer) + " · gen " + d.generation + "\n"}${d.name}\ntest ${pct(d.test)} · ${d.calls} calls per ${unit}`, d => openDesign(d.id));
  const placed = [];
  rows.filter(d => d.seed).sort((a, b) => y(a.test) - y(b.test)).forEach(d => {
    let ly = y(d.test) + 3;
    const lx = x(d.calls) + 7;
    placed.filter(p => Math.abs(p.x - lx) < 90).forEach(p => { if (Math.abs(p.y - ly) < 11) ly = p.y + 11; });
    placed.push({x: lx, y: ly});
    text(svg, lx, ly, SHORT_REF[d.name] || d.name.replace("Dynamic Assignment of Roles", "Dynamic roles").replace("Step-back Abstraction", "Step-back"), "muted-label");
  });
  text(svg, (42 + width - 12) / 2, height - 3, `Worker calls per ${unit} (log)`, "muted-label", "middle");
  svg.append("text").attr("transform", `translate(11,${height / 2}) rotate(-90)`).attr("class", "muted-label").attr("text-anchor", "middle").text("Test score");
}
function renderPanelForest() {
  const exp = state.panel, panel = DATA.panels[exp], ref = state.panelRef;
  const pooled = panel.pooled ? "pooled over cells" : "re-run in the same cell";
  $("#panel-forest-title").textContent = `Against ${SHORT_REF[ref] || ref}`;
  $("#panel-forest-sub").textContent = `${panel.worker} worker · ${ref === panel.strongest ? "strongest reference" : "alternative reference"} · ${pooled}`;
  const rows = [...panel.cells].sort(byDesigner).map(cell => ({
    label: designerShort(cell.designer) + (exp === "mgsm" && cell.designer === "qwen30" ? " (self)" : ""),
    value: cell.references[ref], highlight: cell.designer === state.panelSelected,
    sub: `${cell.selectedName} · gen ${cell.selectedGeneration}${cell.tied > 1 ? ` (${cell.tied}-way tie)` : ""} · test ${pct(cell.test)}`,
    onClick: () => { state.panelSelected = cell.designer; renderPanelForest(); renderPanelTable(); renderPanelScatter(); renderPanelCost(); },
  }));
  const extreme = exp === "mgsm" ? [-8, 6] : null;
  forest("#panel-forest", rows, {domain: extreme, left: 130, right: 150, rowHeight: 30,
    axisLabel: `Selected design minus ${SHORT_REF[ref] || ref} (${panel.metric === "F1" ? "F1" : "points"})`});
  const values = panel.cells.map(c => c.references[ref]).filter(Boolean);
  $("#panel-forest-note").textContent = `${values.filter(above).length} interval(s) above zero, ${values.filter(below).length} below, ${values.filter(v => !above(v) && !below(v)).length} include zero.` +
    (exp === "mgsm" ? " Nemotron-Nano (−46.9 vs Debate) is off scale." : "") +
    " Recomputed from the archives with 4,000 paired resamples; matches the written tables to rounding.";
  const cell = panel.cells.find(c => c.designer === state.panelSelected);
  const detail = clear($("#panel-detail"));
  detail.append(el("strong", `${designerName(cell.designer)} · “${cell.selectedName}”`));
  detail.append(el("p", `Generation ${cell.selectedGeneration}${cell.tied > 1 ? ` (${cell.tied}-way validation tie, earliest kept; tied designs test ${cell.tiedTests.map(pct).join(" / ")})` : ""}: validation ${pct(cell.validation)}, test ${pct(cell.test)}. Selected design: ${cell.selectedCalls ?? "–"} worker calls per ${exp === "arc" ? "task" : "question"}; all of this designer's designs average ${fmt(cell.meanCalls)}.`));
  const open = el("button", "Open this design's diagram →", "source");
  open.addEventListener("click", () => openDesign(cell.selected));
  detail.append(open);
}
function renderMultiples() {
  const exp = state.panel, panel = DATA.panels[exp];
  const host = clear($("#panel-multiples"));
  const designs = panel.designs;
  const yExtent = d3.extent(designs.filter(d => d.validation != null), d => d.validation);
  const maxGen = d3.max(designs, d => typeof d.generation === "number" ? d.generation : 0);
  [...panel.cells].sort(byDesigner).forEach(cell => {
    const box = el("div", null, "multiple");
    const h = el("h4", designerName(cell.designer));
    h.append(el("span", `selected g${cell.selectedGeneration} · test ${pct(cell.test)}`));
    box.append(h);
    const plot = el("div", null, "chart");
    box.append(plot);
    host.append(box);
    const {svg, width} = chart(plot, 150, 300);
    const x = d3.scaleLinear().domain([0, maxGen + 1]).range([30, width - 8]);
    const y = d3.scaleLinear().domain([Math.max(0, yExtent[0] - 3), Math.min(100, yExtent[1] + 3)]).nice().range([128, 8]);
    yGrid(svg, y, 30, width - 8, 3);
    leftAxis(svg, y, 30, 3);
    bottomAxis(svg, x, 128, 6);
    const rows = designs.filter(d => d.cell === cell.cell);
    const seeds = rows.filter(d => d.seed && d.validation != null);
    if (seeds.length) {
      const [lo, hi] = d3.extent(seeds, d => d.validation);
      svg.append("rect").attr("x", 30).attr("width", width - 38).attr("y", y(hi)).attr("height", Math.max(1, y(lo) - y(hi)))
        .attr("fill", "var(--cp-accent-soft)");
    }
    const generated = rows.filter(d => !d.seed && d.validation != null).sort((a, b) => a.generation - b.generation || a.attempt - b.attempt);
    let best = -Infinity;
    const envelope = generated.map(d => ({g: d.generation, v: (best = Math.max(best, d.validation))}));
    svg.append("path").datum(envelope).attr("d", d3.line().x(d => x(d.g)).y(d => y(d.v)).curve(d3.curveStepAfter))
      .attr("fill", "none").attr("stroke", "var(--cp-accent)").attr("stroke-width", 1.4).attr("opacity", .7);
    const points = svg.append("g").selectAll("circle").data(generated).join("circle")
      .attr("cx", d => x(d.generation)).attr("cy", d => y(d.validation)).attr("r", d => d.selected ? 6 : 3.6)
      .attr("fill", d => d.test == null ? "var(--cp-surface)" : d.significance === "better" ? "var(--cp-success)" : d.significance === "worse" ? "var(--cp-danger)" : "var(--cp-border-strong)")
      .attr("stroke", d => d.selected ? "var(--cp-text)" : d.test == null ? "var(--cp-text-muted)" : "var(--cp-surface)")
      .attr("stroke-width", d => d.selected ? 2 : 1);
    interactive(points, d => `${d.name}\nGeneration ${d.generation} · validation ${pct(d.validation)} · test ${pct(d.test)}\n${d.vsStrongest ? `vs ${SHORT_REF[panel.strongest]}: ${interval(d.vsStrongest)}` : "No test score"}\n${d.calls ?? "–"} calls per ${exp === "arc" ? "task" : "question"}`, d => openDesign(d.id));
  });
  const generated = designs.filter(d => !d.seed);
  const tally = d3.rollup(generated, v => v.length, d => d.significance || "untested");
  $("#panel-multiples-note").textContent = `Against ${SHORT_REF[panel.strongest]}: ${tally.get("better") || 0} better, ${tally.get("same") || 0} level, ${tally.get("worse") || 0} worse, ${tally.get("untested") || 0} untested (fresh bootstrap per design).` +
    (exp === "mmlu" ? " findings.md reports 12 better — borderline designs flip with resampling." : exp === "mgsm" ? " findings.md reports 0 better and 200 worse — borderline designs flip with resampling." : "");
}
function renderPanelScatter() {
  const exp = state.panel, panel = DATA.panels[exp];
  const threshold = panel.brokenThreshold == null ? -1 : panel.brokenThreshold * 100;
  const rows = panel.designs.filter(d => !d.seed && d.test != null && d.validation >= threshold);
  $("#panel-scatter-sub").textContent = `Spearman ${panel.spearman} over ${panel.spearmanN} working designs (${exp === "mmlu" ? "written: 0.64" : exp === "mgsm" ? "written: 0.93" : "recomputed"}).`;
  const {svg, width, height} = chart("#panel-scatter", 320, 340);
  const all = rows.flatMap(d => [d.validation, d.test]);
  const domain = [Math.max(0, d3.min(all) - 3), Math.min(100, d3.max(all) + 3)];
  const x = d3.scaleLinear().domain(domain).nice().range([42, width - 10]);
  const y = d3.scaleLinear().domain(domain).nice().range([height - 34, 10]);
  yGrid(svg, y, 42, width - 10, 5);
  leftAxis(svg, y, 42, 5);
  bottomAxis(svg, x, height - 34, 5);
  svg.append("line").attr("x1", x(x.domain()[0])).attr("y1", y(y.domain()[0])).attr("x2", x(x.domain()[1])).attr("y2", y(y.domain()[1]))
    .attr("stroke", "var(--cp-border-strong)").attr("stroke-dasharray", "4 4");
  const points = svg.append("g").selectAll("circle").data(rows).join("circle")
    .attr("cx", d => x(d.validation)).attr("cy", d => y(d.test)).attr("r", d => d.selected ? 6 : 3.4)
    .attr("fill", d => d.designer === state.panelSelected ? "var(--cp-accent)" : "var(--cp-border-strong)")
    .attr("opacity", d => d.designer === state.panelSelected ? 1 : .55)
    .attr("stroke", d => d.selected ? "var(--cp-text)" : "none").attr("stroke-width", 2);
  interactive(points, d => `${designerName(d.designer)} · gen ${d.generation}\n${d.name}\nvalidation ${pct(d.validation)} · test ${pct(d.test)}`, d => openDesign(d.id));
  text(svg, (42 + width - 10) / 2, height - 4, "Validation score", "muted-label", "middle");
  svg.append("text").attr("transform", `translate(11,${height / 2}) rotate(-90)`).attr("class", "muted-label").attr("text-anchor", "middle").text("Test score");
}
function renderPanelTable() {
  const exp = state.panel, panel = DATA.panels[exp];
  const cells = [...panel.cells].sort(byDesigner);
  makeTable("#panel-table", ["Designer", "Gens", "Selected (gen)", "Val", "Test", `vs ${SHORT_REF[panel.strongest]}`, "≥ seed mean", "Calls/q", "Broken"],
    cells.map(c => [designerName(c.designer) + (exp === "mgsm" && c.designer === "qwen30" ? " (self)" : ""), c.generations,
      `${c.selectedName.length > 34 ? c.selectedName.slice(0, 32) + "…" : c.selectedName} (${c.selectedGeneration})${c.tied > 1 ? "*" : ""}`,
      pct(c.validation), pct(c.test), interval(c.references[panel.strongest]), c.aboveSeedMean.join("/"), fmt(c.meanCalls),
      c.broken ? c.broken.join("/") : "–"]),
    {selected: i => cells[i].designer === state.panelSelected, activate: i => { state.panelSelected = cells[i].designer; renderPanelForest(); renderPanelTable(); renderPanelScatter(); renderPanelCost(); }});
  $("#panel-table-note").textContent = `* validation tie, earliest generation kept. Calls/q = mean over all of the designer's generated designs (validation). ≥ seed mean counts tested designs at or above the mean of the seeds re-run in that cell.` +
    (exp === "mgsm" ? " One gpt-oss-20b design timed out on test and is untested." : exp === "arc" ? " One Qwen3.5-27B design timed out on test." : "");
}
