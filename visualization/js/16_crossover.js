// ---- 03 Designer x worker crossover ---------------------------------------------------
const XO = DATA.crossover;
const XO_NAME = {sonnet: "Claude Sonnet 5.5", haiku: "Claude Haiku 5.5", luna: "GPT-6 Luna", random: "Random recombination"};
const XO_SHORT = {sonnet: "Sonnet", haiku: "Haiku", luna: "Luna", random: "Random"};
const XO_COLOR = {sonnet: "accent", haiku: "link", luna: "warning", random: "text-muted"};
const XO_SPLIT = {drop: "DROP-hard", arc: "ARC-hard v2"};
const XO_DESIGNERS = ["luna", "haiku", "sonnet"];
const XO_TZ = "Europe/Paris";
const xoState = {ref: "vsControl", split: "drop", costSplit: "drop"};
const xoFill = key => `var(--cp-${XO_COLOR[key] || "text-muted"})`;
const xoNeg = v => v && {estimate: -v.estimate, low: -v.high, high: -v.low};
const xoInt = v => v ? `${signed(v.estimate)} [${signed(v.low)}, ${signed(v.high)}]` : "–";
function xoLabel(s) { return s.designer === s.worker ? `${XO_SHORT[s.designer]} for itself` : `${XO_SHORT[s.designer]} for ${XO_SHORT[s.worker]}`; }
function xoSearches(split) { return XO.searches.filter(s => s.split === split); }
function xoFind(split, designer, worker, rep) { return XO.searches.find(s => s.split === split && s.designer === designer && s.worker === worker && s.rep === rep); }
function xoMean(split, designer, worker) { return d3.mean(XO.searches.filter(s => s.split === split && s.designer === designer && s.worker === worker), s => s.test); }
function xoCompare(split, worker, a, b, rep = "mean") {
  const hit = XO.comparisons.find(c => c.split === split && c.worker === worker && c.rep === rep && c.a === a && c.b === b);
  if (hit) return hit.delta;
  const flipped = XO.comparisons.find(c => c.split === split && c.worker === worker && c.rep === rep && c.a === b && c.b === a);
  return flipped ? xoNeg(flipped.delta) : null;
}
function xoSelected(s) { return s.designs.find(d => d.selected); }
function xoControlVal(split, worker) {
  const row = XO.screen.find(r => r.split === split && r.worker === worker);
  const agent = row?.agents.find(a => split === "drop" ? /minimal answer format/.test(a.name) : a.name === "Format-Explicit Code CoT");
  return agent?.val;
}
function xoTime(t, withDay = true) {
  const options = {timeZone: XO_TZ, hour: "2-digit", minute: "2-digit", hour12: false};
  if (withDay) Object.assign(options, {weekday: "short", day: "numeric", month: "short"});
  return new Intl.DateTimeFormat("en-GB", options).format(new Date(t * 1000));
}

function renderCrossover() {
  const all = XO.searches, designs = all.reduce((n, s) => n + s.designs.length, 0);
  const ops = XO.ops;
  $("#xo-lead").textContent = `Claude Sonnet 5.5, Claude Haiku 5.5 and GPT-6 Luna designed agents for GPT-6 Luna and Claude Sonnet 5.5 workers on two splits built so that no fixed agent is near the ceiling. ${all.length} searches, two replicates each, ${designs} generated designs, ${d3.format(",")(Math.round(ops.total))} AI credits.`;
  renderXoMetrics();
  renderXoAnswers();
  renderXoInteraction();
  segmented("#xo-ref", "ref", xoState.ref, value => { xoState.ref = value; renderXoForest(); });
  renderXoForest();
  segmented("#xo-split", "split", xoState.split, value => { xoState.split = value; renderXoMultiples(); });
  renderXoMultiples();
  segmented("#xo-cost-split", "split", xoState.costSplit, value => { xoState.costSplit = value; renderXoCost(); });
  renderXoCost();
  renderXoReplicates();
  renderXoMotifs();
  renderXoFingerprint();
  renderXoFunnel();
  renderXoAttribution();
  renderXoOps();
  renderXoCalls();
  renderXoSpend();
  renderXoCaveats();
}

function renderXoMetrics() {
  const best = XO.searches.reduce((a, b) => (b.test > a.test ? b : a));
  const e = XO.effects;
  const sonnetSelf = ["a", "b"].map(r => xoFind("drop", "sonnet", "sonnet", r));
  const metrics = [
    ["Searches", String(XO.searches.length), `${xoSearches("drop").length} on DROP-hard, ${xoSearches("arc").length} on ARC-hard v2 · 15 designs each, plus two random-recombination controls`],
    ["Best design of the study", pct(best.test), `${XO_SHORT[best.designer]} for itself, ${XO_SPLIT[best.split]} rep ${best.rep}: “${best.selectedName}” (see caveat)`, "accent"],
    ["Worker vs designer effect", `${signed(e.worker.estimate)} vs ${signed(e.designer.estimate)}`, `DROP-hard 2 × 2, points of F1 · interaction ${xoInt(e.interaction)}`],
    ["First win over format-CoT", sonnetSelf.map(s => signed(s.vsControl.estimate)).join(", "), "Sonnet designing for itself on DROP-hard, both intervals above 0, at 5–10× format-CoT's cost"],
  ];
  const host = clear($("#xo-metrics"));
  metrics.forEach(([label, value, detail, cls]) => {
    const card = el("article", null, "metric");
    card.append(el("div", label, "label"), el("div", value, `value${cls ? " " + cls : ""}`), el("div", detail, "detail"));
    host.append(card);
  });
}

function renderXoAnswers() {
  const dropSH = xoCompare("drop", "luna", "sonnet", "haiku"), arcSH = xoCompare("arc", "luna", "sonnet", "haiku");
  const weak = xoCompare("drop", "sonnet", "haiku", "sonnet");
  const lunaDrop = [xoCompare("drop", "luna", "sonnet", "luna"), xoCompare("drop", "luna", "haiku", "luna")];
  const lunaArc = xoCompare("arc", "luna", "sonnet", "luna");
  const haikuSonnet = ["a", "b"].map(r => xoFind("drop", "haiku", "sonnet", r));
  const lunaReps = ["a", "b"].map(r => xoFind("arc", "luna", "luna", r));
  const randomDrop = XO.vsRandom.filter(v => v.split === "drop" && v.designer === "luna");
  const cards = [
    ["STRONGER DESIGNER → WEAKER WORKER", `${signed(dropSH.estimate)} · ${signed(arcSH.estimate)}`, "", "Sonnet minus Haiku, both designing for GPT-6 Luna (DROP-hard · ARC-hard).",
      `No measurable gain on DROP-hard (${xoInt(dropSH)}), where both Claude designers find designs 8–10 points above the best seed. A gain on ARC-hard v2 (${xoInt(arcSH)}), +7.0 in replicate a and +2.1 in b.`, "xover.answers"],
    ["WEAKER DESIGNER → STRONGER WORKER", signed(weak.estimate), "bad", "Haiku minus Sonnet, both designing for Claude Sonnet 5.5 (DROP-hard).",
      `Haiku's designs for Sonnet only matched one-call format-CoT (${haikuSonnet.map(s => signed(s.vsControl.estimate)).join(" and ")}) and fell ${xoInt(weak)} below Sonnet's designs for itself. The designer effect sits on the strong worker.`, "xover.effects"],
    ["GPT-6 LUNA AS ITS OWN DESIGNER", `${signed(xoNeg(lunaDrop[0]).estimate)} · ${signed(xoNeg(lunaArc).estimate)}`, "", "Luna minus Sonnet as designer for Luna (DROP-hard · ARC-hard).",
      `The weakest designer on DROP-hard (Sonnet ${signed(lunaDrop[0].estimate)}, Haiku ${signed(lunaDrop[1].estimate)} ahead) and no better than random recombination (${randomDrop.map(v => signed(v.delta.estimate)).join(", ")}). On ARC-hard it ties Sonnet and wrote the best design of the study (${pct(lunaReps[0].test)}), yet its replicate b scored ${pct(lunaReps[1].test)}.`, "xover.answers"],
  ];
  const host = clear($("#xo-answers"));
  cards.forEach(([eyebrow, number, cls, caption, body, ref]) => {
    const card = el("article", null, "card finding");
    card.append(el("div", eyebrow, "eyebrow"), el("div", number, `num${cls ? " " + cls : ""}`), el("h3", caption), el("p", body, "grow"));
    sourceButton(card, ref, "Evidence");
    host.append(card);
  });
}

function renderXoInteraction() {
  const {svg, width} = chart("#xo-interaction", 300, 380);
  const refs = XO.references.drop;
  const workers = [["luna", "GPT-6 Luna worker", null], ["sonnet", "Claude Sonnet 5.5 worker", "6 4"]];
  const points = [];
  workers.forEach(([w]) => XO_DESIGNERS.forEach(d => ["a", "b"].forEach(r => { const s = xoFind("drop", d, w, r); if (s) points.push(s); })));
  const bands = workers.map(([w]) => { const ag = refs[w].agents.find(a => /minimal answer format/.test(a.name)); return {w, lo: Math.min(ag.run, ag.rerun), hi: Math.max(ag.run, ag.rerun)}; });
  const values = [...points.map(s => s.test), ...bands.flatMap(b => [b.lo, b.hi])];
  const y = d3.scaleLinear().domain([Math.floor(d3.min(values) - 2), Math.ceil(d3.max(values) + 2)]).range([262, 18]);
  const x = d3.scalePoint().domain(XO_DESIGNERS).range([80, width - 150]).padding(.3);
  yGrid(svg, y, 46, width - 20, 5);
  leftAxis(svg, y, 46, 5);
  text(svg, 0, 12, "Test F1", "muted-label");
  bands.forEach(b => {
    const g = svg.append("g").datum(b);
    g.append("rect").attr("x", 46).attr("width", width - 66).attr("y", y(b.hi) - 1).attr("height", Math.max(2, y(b.lo) - y(b.hi) + 2))
      .attr("fill", "var(--cp-text-muted)").attr("opacity", .14);
    text(g, 52, y(b.hi) - 4, `${XO_SHORT[b.w]} format-CoT`, "muted-label");
    interactive(g, d => `${XO_NAME[d.w]}, one call of format-CoT on the same 300 questions\nrun and re-run: ${fmt(d.lo)}–${fmt(d.hi)} F1`);
  });
  workers.forEach(([w, label, dash]) => {
    const means = XO_DESIGNERS.map(d => ({d, v: xoMean("drop", d, w)})).filter(m => m.v != null);
    svg.append("path").datum(means).attr("fill", "none").attr("stroke", "var(--cp-text-soft)").attr("stroke-width", 2).attr("stroke-dasharray", dash)
      .attr("d", d3.line().x(m => x(m.d)).y(m => y(m.v)));
    const last = means[means.length - 1];
    text(svg, x(last.d) + 14, y(last.v) + 4, label, "chart-label");
  });
  const shape = w => w === "luna" ? d3.symbolCircle : d3.symbolSquare;
  const reps = svg.append("g").selectAll("path").data(points).join("path")
    .attr("transform", s => `translate(${x(s.designer) + (s.rep === "a" ? -9 : 9)},${y(s.test)})`)
    .attr("d", s => d3.symbol().type(shape(s.worker)).size(46)()).attr("fill", s => xoFill(s.designer)).attr("opacity", .55);
  interactive(reps, s => `${xoLabel(s)} · rep ${s.rep}\n“${s.selectedName}” (gen ${s.selectedGen})\ntest ${pct(s.test)} · vs format-CoT ${xoInt(s.vsControl)}`, s => openDesign(xoSelected(s).id));
  const means = [];
  workers.forEach(([w]) => XO_DESIGNERS.forEach(d => { const v = xoMean("drop", d, w); if (v != null) means.push({d, w, v}); }));
  const meanMarks = svg.append("g").selectAll("path").data(means).join("path")
    .attr("transform", m => `translate(${x(m.d)},${y(m.v)})`).attr("d", m => d3.symbol().type(shape(m.w)).size(150)())
    .attr("fill", m => xoFill(m.d)).attr("stroke", "var(--cp-surface)").attr("stroke-width", 1.5);
  interactive(meanMarks, m => `${XO_NAME[m.d]} designing for ${XO_NAME[m.w]}\nmean of replicates: ${pct(m.v)}`);
  svg.append("g").attr("class", "axis").attr("transform", "translate(0,262)").call(d3.axisBottom(x).tickSize(0).tickPadding(10).tickFormat(d => `${XO_SHORT[d]} designs`));
  const legend = clear($("#xo-interaction-legend"));
  [["50%", "Luna worker: circles, solid line"], ["2px", "Sonnet worker: squares, dashed line"]].forEach(([radius, label]) => {
    const s = el("span"), i = el("i", null, "dot");
    i.style.background = "var(--cp-text-soft)"; i.style.borderRadius = radius;
    s.append(i, document.createTextNode(label)); legend.append(s);
  });
  XO_DESIGNERS.forEach(d => { const s = el("span"); const i = el("i", null, "dot"); i.style.background = xoFill(d); s.append(i, document.createTextNode(`${XO_SHORT[d]} designer`)); legend.append(s); });
  const e = XO.effects;
  forest("#xo-effects", [
    {group: "Haiku/Sonnet × Luna/Sonnet, replicates averaged", label: "Worker effect", sub: "Sonnet minus Luna working, mean over designers", value: e.worker},
    {group: "Haiku/Sonnet × Luna/Sonnet, replicates averaged", label: "Designer effect", sub: "Sonnet minus Haiku designing, mean over workers", value: e.designer},
    {group: "Haiku/Sonnet × Luna/Sonnet, replicates averaged", label: "Interaction", sub: "Designer effect on Sonnet minus on Luna", value: e.interaction},
  ], {domain: [-2, 12], left: 120, right: 132, rowHeight: 24, minWidth: 380, axisLabel: "Effect on test (F1 points)", leftLabel: "", rightLabel: ""});
}

function renderXoForest() {
  const ref = xoState.ref;
  const vsRandom = (s) => XO.vsRandom.find(v => v.split === s.split && v.designer === s.designer && v.rep === s.rep && s.worker === "luna")?.delta;
  const value = s => ref === "vsRandom" ? vsRandom(s) : s[ref];
  const groups = [["drop", "luna", "DROP-hard · GPT-6 Luna worker"], ["drop", "sonnet", "DROP-hard · Claude Sonnet 5.5 worker"], ["arc", "luna", "ARC-hard v2 · GPT-6 Luna worker"]];
  const rows = [];
  groups.forEach(([split, worker, group]) => {
    const refName = split === "drop" ? "format-CoT" : "Format-Explicit Code CoT";
    const note = ref === "vsControl" ? `vs ${refName}` : ref === "vsBestSeed" ? "vs best seed (same search)" : "vs random recombination";
    ["sonnet", "haiku", "luna"].forEach(d => ["a", "b"].forEach(r => {
      const s = xoFind(split, d, worker, r);
      if (!s) return;
      rows.push({group, groupNote: note, label: `${xoLabel(s)} · ${r}`, sub: `“${s.selectedName}” (gen ${s.selectedGen}) · test ${pct(s.test)}`,
        value: value(s), note: ref === "vsRandom" ? "No random control for this worker" : null, onClick: () => openDesign(xoSelected(s).id)});
    }));
    if (worker === "luna" && ref !== "vsRandom") {
      const random = XO.random[split];
      rows.push({group, label: "Random recombination", style: "control", sub: `No designer · test ${pct(random.test)}`, value: random[ref],
        onClick: () => openDesign(random.designs.find(d => d.selected).id)});
    }
  });
  forest("#xo-forest", rows, {domain: [-12, 30], left: 150, right: 140, rowHeight: 23, minWidth: 520, axisLabel: "Selected design minus reference on test (points; DROP-hard in F1)"});
  const searches = rows.filter(r => r.style !== "control" && r.value);
  const nAbove = searches.filter(r => above(r.value)).length, nBelow = searches.filter(r => below(r.value)).length;
  $("#xo-forest-sub").textContent = {
    vsControl: "The strongest one-call agent on the same test questions: CoT told the answer format (DROP-hard) and format-explicit code CoT (ARC-hard v2).",
    vsBestSeed: "The best hand-designed seed (multi-call agents included), tested once per worker and shared across searches.",
    vsRandom: "Random recombination of the seeds with no designer, same GPT-6 Luna worker and budget.",
  }[ref];
  $("#xo-forest-note").textContent = `${searches.length} searches: ${nAbove} intervals above 0, ${nBelow} below. Paired bootstrap, 10,000 resamples, over questions (DROP-hard) or tasks with passes averaged (ARC-hard). Intervals exclude run-to-run noise: format-CoT re-runs differ by ${fmt(Math.abs(XO.references.drop.luna.rerunSpread.estimate))} (Luna) and ${fmt(Math.abs(XO.references.drop.sonnet.rerunSpread.estimate))} (Sonnet) F1. Click a row to open the design.`;
}

function renderXoMultiples() {
  const split = xoState.split;
  const host = clear($("#xo-multiples"));
  const runs = [...xoSearches(split).sort((a, b) => (a.worker > b.worker) - (a.worker < b.worker) || XO_DESIGNERS.indexOf(b.designer) - XO_DESIGNERS.indexOf(a.designer) || (a.rep > b.rep) - (a.rep < b.rep)),
    {...XO.random[split], designer: "random", worker: "luna", rep: "", split}];
  const values = runs.flatMap(s => [...s.designs.flatMap(d => [d.val, d.test]), ...s.seeds.map(d => d.val)]).filter(v => v != null);
  const y0 = d3.scaleLinear().domain([Math.max(0, d3.min(values) - 3), Math.min(100, d3.max(values) + 3)]).nice();
  runs.forEach(s => {
    const box = el("div", null, "multiple");
    const title = el("h4", s.designer === "random" ? "Random recombination · no designer" : `${xoLabel(s)} · rep ${s.rep}`);
    title.append(el("span", `selected ${pct(s.test)}`));
    box.append(title);
    const plot = el("div", null, "chart");
    box.append(plot);
    host.append(box);
    const {svg, width} = chart(plot, 172, 300);
    const x = d3.scaleLinear().domain([0.5, 15.5]).range([34, width - 8]);
    const y = y0.copy().range([152, 10]);
    yGrid(svg, y, 34, width - 8, 4);
    leftAxis(svg, y, 34, 4);
    const seedVals = s.seeds.map(d => d.val).filter(v => v != null);
    svg.append("rect").attr("x", 34).attr("width", width - 42).attr("y", y(d3.max(seedVals))).attr("height", Math.max(1, y(d3.min(seedVals)) - y(d3.max(seedVals))))
      .attr("fill", "var(--cp-text-muted)").attr("opacity", .12);
    const control = xoControlVal(split, s.worker);
    if (control != null) svg.append("line").attr("x1", 34).attr("x2", width - 8).attr("y1", y(control)).attr("y2", y(control)).attr("stroke", "var(--cp-text-muted)").attr("stroke-dasharray", "4 3");
    svg.append("g").attr("class", "axis").attr("transform", "translate(0,152)").call(d3.axisBottom(x).tickValues([1, 5, 10, 15]).tickSize(3).tickPadding(5));
    const tested = s.designs.filter(d => d.test != null);
    svg.append("g").selectAll("line").data(tested).join("line").attr("x1", d => x(d.gen)).attr("x2", d => x(d.gen)).attr("y1", d => y(d.val)).attr("y2", d => y(d.test))
      .attr("stroke", xoFill(s.designer)).attr("stroke-width", 1.4).attr("opacity", .7);
    const dots = svg.append("g").selectAll("circle").data(s.designs).join("circle").attr("cx", d => x(d.gen)).attr("cy", d => y(d.val))
      .attr("r", d => d.selected ? 5.5 : 3.6).attr("fill", xoFill(s.designer)).attr("opacity", d => d.selected ? 1 : .6)
      .attr("stroke", d => d.selected ? "var(--cp-text)" : "none").attr("stroke-width", 1.5);
    const rings = svg.append("g").selectAll("circle").data(tested).join("circle").attr("cx", d => x(d.gen)).attr("cy", d => y(d.test))
      .attr("r", d => d.selected ? 6.5 : 4.5).attr("fill", "var(--cp-surface)").attr("stroke", d => d.selected ? "var(--cp-text)" : xoFill(s.designer)).attr("stroke-width", d => d.selected ? 2.6 : 1.6);
    const describe = d => `${d.name} · generation ${d.gen}${d.selected ? " · selected on validation" : ""}\nvalidation ${pct(d.val)}${d.test != null ? ` · test ${pct(d.test)}` : " · not tested"}${d.calls != null ? `\n${d.calls} worker calls per ${split === "arc" ? "task run" : "question"} · ${d.credits} credits` : ""}${d.cue ? "\nWrites an answer-format instruction" : ""}${d.loo ? "\nLeave-one-out over the demonstrations" : ""}${d.dihedral ? "\nDihedral frames" : ""}`;
    interactive(dots, describe, d => openDesign(d.id));
    interactive(rings, describe, d => openDesign(d.id));
    box.append(el("p", `Best validation ${pct(s.bestVal)} · ${s.aboveBestSeed ?? "–"} of 15 above the best seed · ${s.pickedBest ? "picked the best tested design" : `best tested ${pct(s.bestTested)}`}`, "footnote"));
  });
  const picked = xoSearches(split).filter(s => s.pickedBest).length;
  $("#xo-multiples-note").textContent = split === "drop"
    ? `DROP-hard: 128 validation and 300 test questions; scores are F1. Validation picked the best of the five tested designs in ${picked} of ${xoSearches(split).length} searches. Seeds: the seven hand-designed agents (band) on validation.`
    : `ARC-hard v2: 30 validation and 71 test tasks, two passes each; scores are exact-match accuracy. Validation picked the best of the five tested designs in ${picked} of ${xoSearches(split).length} searches; at 30 tasks one task is 3.3 points.`;
}

function renderXoCost() {
  const split = xoState.costSplit;
  const {svg, width, height} = chart("#xo-cost", 340, 420);
  const pts = [];
  const seen = new Set();
  xoSearches(split).forEach(s => {
    s.designs.filter(d => d.test != null && d.testCredits != null).forEach(d => pts.push({kind: d.selected ? "selected" : "tested", s, d, x: d.selected && s.credits ? s.credits : d.testCredits, y: d.test, label: d.name}));
    s.seeds.filter(d => d.test != null && d.testCredits != null).forEach(d => {
      const key = `${s.worker}|${d.name}`;
      if (seen.has(key)) return;
      seen.add(key);
      pts.push({kind: "seed", s, d, x: d.testCredits, y: d.test, label: d.name});
    });
  });
  Object.entries(XO.references[split]).forEach(([worker, ref]) => ref.agents.filter(a => a.run != null && a.credits).forEach(a =>
    pts.push({kind: "reference", worker, x: a.credits, y: a.run, label: a.name})));
  const r = XO.random[split];
  if (r.test != null && r.credits) pts.push({kind: "random", x: r.credits, y: r.test, label: `Random recombination: ${r.selectedName}`});
  const x = d3.scaleLog().domain([d3.min(pts, p => p.x) / 1.4, d3.max(pts, p => p.x) * 1.4]).range([48, width - 14]);
  const y = d3.scaleLinear().domain([d3.min(pts, p => p.y) - 3, Math.min(100, d3.max(pts, p => p.y) + 3)]).nice().range([height - 40, 14]);
  yGrid(svg, y, 48, width - 14, 5);
  leftAxis(svg, y, 48, 5);
  const ticks = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10].filter(t => t >= x.domain()[0] && t <= x.domain()[1]);
  svg.append("g").attr("class", "axis").attr("transform", `translate(0,${height - 40})`).call(d3.axisBottom(x).tickValues(ticks).tickFormat(d3.format("~g")).tickSize(4).tickPadding(7));
  text(svg, (48 + width) / 2, height - 6, `Credits per ${split === "arc" ? "task run" : "question"} on test (log)`, "muted-label", "middle");
  text(svg, 0, 10, split === "arc" ? "Test %" : "Test F1", "muted-label");
  // Pareto front: the best score at or below each cost.
  const sorted = [...pts].sort((a, b) => a.x - b.x || b.y - a.y);
  const front = [];
  sorted.forEach(p => { if (!front.length || p.y > front[front.length - 1].y) front.push(p); });
  svg.append("path").datum(front).attr("fill", "none").attr("stroke", "var(--cp-text-muted)").attr("stroke-width", 1.2).attr("stroke-dasharray", "3 3")
    .attr("d", d3.line().x(p => x(p.x)).y(p => y(p.y)).curve(d3.curveStepAfter));
  const order = {tested: 0, seed: 1, reference: 2, random: 3, selected: 4};
  const marks = svg.append("g").selectAll("path").data(pts.sort((a, b) => order[a.kind] - order[b.kind])).join("path")
    .attr("transform", p => `translate(${x(p.x)},${y(p.y)})`)
    .attr("d", p => d3.symbol().type(p.kind === "reference" ? d3.symbolSquare : p.kind === "random" ? d3.symbolDiamond : (p.s?.worker === "sonnet" ? d3.symbolSquare : d3.symbolCircle))
      .size(p.kind === "selected" ? 120 : p.kind === "tested" ? 34 : 60)())
    .attr("fill", p => p.kind === "selected" || p.kind === "tested" ? xoFill(p.s.designer) : "var(--cp-surface)")
    .attr("opacity", p => p.kind === "tested" ? .45 : 1)
    .attr("stroke", p => p.kind === "reference" ? "var(--cp-text)" : p.kind === "seed" || p.kind === "random" ? "var(--cp-text-muted)" : p.kind === "selected" ? "var(--cp-surface)" : "none")
    .attr("stroke-width", 1.4);
  interactive(marks, p => {
    if (p.kind === "reference") return `${p.label} · one call · ${XO_NAME[p.worker]} worker\ntest ${pct(p.y)} · ${p.x.toFixed(3)} credits`;
    if (p.kind === "seed") return `Seed: ${p.label} · ${XO_NAME[p.s.worker]} worker\ntest ${pct(p.y)} · ${p.x.toFixed(3)} credits`;
    if (p.kind === "random") return `${p.label}\ntest ${pct(p.y)} · ${p.x.toFixed(3)} credits`;
    return `${p.label}\n${xoLabel(p.s)} · rep ${p.s.rep}${p.kind === "selected" ? " · selected" : " · tested, not selected"}\ntest ${pct(p.y)} · ${p.x.toFixed(3)} credits`;
  }, p => p.d && p.kind !== "seed" ? openDesign(p.d.id) : null);
  pts.filter(p => p.kind === "reference" && /minimal answer format|Format-Explicit/.test(p.label)).forEach(p =>
    text(svg, x(p.x), y(p.y) + 17, split === "drop" ? `${XO_SHORT[p.worker]} format-CoT` : "one-call control", "muted-label", "middle"));
  const legend = clear($("#xo-cost-legend"));
  const items = [["Selected design (circle Luna, square Sonnet worker)", "var(--cp-accent)", false], ["Other tested designs", "var(--cp-border-strong)", false],
    ["Hand-designed seed", null, true], ["One-call reference", null, true], ["Dashed: best score at or below each cost", null, null]];
  items.forEach(([label, fill, hollow]) => { const s = el("span"); if (hollow != null) { const i = el("i", null, hollow ? "dot hollow" : "dot"); if (fill) i.style.background = fill; s.append(i); } s.append(document.createTextNode(label)); legend.append(s); });
  if (split === "drop") {
    const lunaBest = d3.max(xoSearches("drop").filter(s => s.worker === "luna"), s => s.test);
    const lunaBestS = xoSearches("drop").find(s => s.worker === "luna" && s.test === lunaBest);
    const fc = XO.references.drop.sonnet.agents.find(a => /minimal answer format/.test(a.name));
    const sonnetSelf = xoSearches("drop").filter(s => s.designer === "sonnet" && s.worker === "sonnet");
    $("#xo-cost-sub").textContent = `Same 300 questions for both workers. Luna's best searched design (${pct(lunaBest)} at ${lunaBestS.credits.toFixed(2)} credits) stays below one call of Sonnet with format-CoT (${pct(fc.run)} at ${fc.credits.toFixed(2)}). Sonnet's own designs reach ${sonnetSelf.map(s => fmt(s.test)).join(" and ")} at ${sonnetSelf.map(s => s.credits.toFixed(1)).join(" and ")} credits.`;
  } else {
    const ctrl = XO.references.arc.luna.agents.find(a => a.name === "Format-Explicit Code CoT");
    const sel = xoSearches("arc");
    $("#xo-cost-sub").textContent = `GPT-6 Luna worker, 142 test task runs. Selected designs cost ${d3.min(sel, s => s.credits).toFixed(2)}–${d3.max(sel, s => s.credits).toFixed(2)} credits per task run, ${(d3.min(sel, s => s.credits) / ctrl.credits).toFixed(1)}–${(d3.max(sel, s => s.credits) / ctrl.credits).toFixed(1)}× the one-call control (${pct(ctrl.run)} at ${ctrl.credits.toFixed(2)}). Much of the gain is already in the multi-call seeds.`;
  }
}

function renderXoReplicates() {
  const setups = [];
  [["drop", "luna"], ["drop", "sonnet"], ["arc", "luna"]].forEach(([split, worker]) => ["sonnet", "haiku", "luna"].forEach(d => {
    const a = xoFind(split, d, worker, "a"), b = xoFind(split, d, worker, "b");
    if (a && b) setups.push({split, worker, designer: d, a, b});
  }));
  const rowH = 30, top = 22;
  const {svg, width} = chart("#xo-reps", top + setups.length * rowH + 60, 380);
  const vals = setups.flatMap(r => [r.a.test, r.b.test, r.a.bestTested, r.b.bestTested]);
  const x = d3.scaleLinear().domain([Math.floor(d3.min(vals) - 2), Math.ceil(d3.max(vals) + 2)]).range([150, width - 60]);
  const bottom = top + setups.length * rowH + 14;
  xGrid(svg, x, bottom, top - 8, 6);
  let lastSplit = null;
  setups.forEach((r, i) => {
    const yy = top + i * rowH + 12 + (r.split === "arc" ? 10 : 0);
    if (r.split !== lastSplit) { lastSplit = r.split; text(svg, 0, yy - 16, XO_SPLIT[r.split].toUpperCase(), "group-label"); }
    const g = svg.append("g").datum(r);
    text(g, 140, yy + 4, `${xoLabel({designer: r.designer, worker: r.worker})}`, "chart-label", "end");
    g.append("line").attr("x1", x(r.a.test)).attr("x2", x(r.b.test)).attr("y1", yy).attr("y2", yy).attr("stroke", xoFill(r.designer)).attr("stroke-width", 3).attr("opacity", .5);
    [r.a, r.b].forEach(s => {
      if (s.bestTested > s.test + 0.01) g.append("path").attr("transform", `translate(${x(s.bestTested)},${yy})`).attr("d", d3.symbol().type(d3.symbolDiamond).size(42)()).attr("fill", "none").attr("stroke", xoFill(r.designer)).attr("stroke-width", 1.4);
      g.append("circle").attr("cx", x(s.test)).attr("cy", yy).attr("r", 5.5).attr("fill", xoFill(r.designer)).attr("stroke", "var(--cp-surface)").attr("stroke-width", 1.5);
      text(g, x(s.test), yy - 9, s.rep, "muted-label", "middle");
    });
    text(g, width - 2, yy + 4, `${fmt(Math.abs(r.a.test - r.b.test))} apart`, "muted-label", "end");
    interactive(g, d => `${xoLabel(d)} · ${XO_SPLIT[d.split]}\nrep a: ${pct(d.a.test)} (“${d.a.selectedName}”), best tested ${pct(d.a.bestTested)}\nrep b: ${pct(d.b.test)} (“${d.b.selectedName}”), best tested ${pct(d.b.bestTested)}`);
  });
  bottomAxis(svg, x, bottom + 10, 6);
  text(svg, (150 + width - 60) / 2, bottom + 44, "Selected design on test (DROP-hard F1, ARC-hard %) · ◇ best of the five tested", "muted-label", "middle");
  const picked = XO.searches.filter(s => s.pickedBest).length;
  const gaps = setups.map(r => Math.abs(r.a.test - r.b.test));
  $("#xo-reps-note").textContent = `Replicate gaps run from ${fmt(d3.min(gaps))} to ${fmt(d3.max(gaps))} points. Validation picked the best of the five tested designs in ${picked} of ${XO.searches.length} searches; on ARC-hard, Luna's replicate b tested a design at ${pct(xoFind("arc", "luna", "luna", "b").bestTested)} that validation did not pick.`;
}

function renderXoMotifs() {
  const blocks = [["drop", xoSearches("drop")], ["arc", xoSearches("arc")]];
  const rows = [];
  blocks.forEach(([split, list]) => [...list].sort((a, b) => (a.worker > b.worker) - (a.worker < b.worker) || XO_DESIGNERS.indexOf(b.designer) - XO_DESIGNERS.indexOf(a.designer) || (a.rep > b.rep) - (a.rep < b.rep))
    .forEach(s => rows.push({split, s})));
  const cell = 15, rowH = 21, left = 128;
  const {svg, width} = chart("#xo-motifs", 30 + rows.length * rowH + 40, 400);
  const kind = (split, d) => split === "drop" ? (d.cue ? "cue" : "none") : d.loo && d.dihedral ? "both" : d.loo ? "loo" : d.dihedral ? "dihedral" : "none";
  const fill = {cue: "var(--cp-accent)", loo: "var(--cp-link)", dihedral: "var(--cp-warning)", both: "var(--cp-success)", none: "var(--cp-border)"};
  let yy = 4, current = null;
  rows.forEach(({split, s}) => {
    if (split !== current) { current = split; yy += 16; text(svg, 0, yy, `${XO_SPLIT[split].toUpperCase()} · ${split === "drop" ? "ANSWER-FORMAT INSTRUCTION" : "LEAVE-ONE-OUT · DIHEDRAL FRAMES"}`, "group-label"); yy += 8; }
    const g = svg.append("g");
    text(g, left - 8, yy + 12, `${xoLabel(s)} · ${s.rep}`, "chart-label", "end");
    const squares = g.selectAll("rect").data([...s.designs].sort((a, b) => a.gen - b.gen)).join("rect")
      .attr("x", d => left + (d.gen - 1) * (cell + 2)).attr("y", yy + 2).attr("width", cell).attr("height", cell).attr("rx", 3)
      .attr("fill", d => fill[kind(split, d)]).attr("stroke", d => d.selected ? "var(--cp-text)" : "none").attr("stroke-width", 2);
    interactive(squares, d => `${xoLabel(s)} · rep ${s.rep} · generation ${d.gen}${d.selected ? " · selected" : ""}\n${d.name}\n${split === "drop" ? (d.cue ? "Tells the worker the answer's surface form" : "No answer-format instruction") : [d.loo ? "Leave-one-out over demonstrations" : null, d.dihedral ? "Dihedral frames" : null].filter(Boolean).join(" · ") || "Neither motif"}\nvalidation ${pct(d.val)}${d.test != null ? ` · test ${pct(d.test)}` : ""}`, d => openDesign(d.id));
    const n = split === "drop" ? s.designs.filter(d => d.cue).length : s.designs.filter(d => d.loo).length;
    text(g, left + 15 * (cell + 2) + 6, yy + 13, split === "drop" ? `${n}/15` : `${n} LOO`, "muted-label");
    yy += rowH;
  });
  const legend = clear($("#xo-motifs-legend"));
  [["Answer-format instruction", "cue"], ["Leave-one-out", "loo"], ["Dihedral frames", "dihedral"], ["Both", "both"], ["Neither", "none"]].forEach(([label, k]) => {
    const s = el("span"); const i = el("i", null, "dot"); i.style.background = fill[k]; i.style.borderRadius = "2px"; s.append(i, document.createTextNode(label)); legend.append(s);
  });
}

async function renderXoFingerprint() {
  const host = $("#xo-fingerprint");
  try { await loadAtlas(); } catch (error) { clear(host).append(el("p", `Could not unpack the design archive: ${error.message}`, "empty")); return; }
  if (state.view !== "crossover") return;
  const dw = ATLAS.space?.designerWorker;
  if (!dw || !dw.layers) { clear(host).append(el("p", "No crossover similarity data in this build.", "empty")); return; }
  const order = ["structural", "tree", "graph", "tokens", "prompts", "code", "rationale", "behaviour"].filter(l => dw.layers[l]);
  const keys = [["both", "Same designer and worker (other replicate)", "accent"], ["designer", "Same designer, other worker", "link"], ["worker", "Other designer, same worker", "success"], ["neither", "Neither", "border-strong"]];
  const rowH = 30;
  const {svg, width} = chart(host, 24 + order.length * rowH + 40, 380);
  const x = d3.scaleLinear().domain([0, 1]).range([112, width - 10]);
  const expectedCuts = [dw.expected.both, dw.expected.both + dw.expected.designer, dw.expected.both + dw.expected.designer + dw.expected.worker];
  order.forEach((layer, i) => {
    const yy = 20 + i * rowH;
    const v = dw.layers[layer];
    const g = svg.append("g").datum({layer, v});
    text(g, 104, yy + 13, SP_LAYER_SHORT[layer] || layer, "chart-label", "end");
    let start = 0;
    keys.forEach(([k, , c]) => {
      const share = v.shares[k];
      g.append("rect").attr("x", x(start)).attr("y", yy + 2).attr("width", Math.max(0, x(start + share) - x(start))).attr("height", 18).attr("fill", `var(--cp-${c})`).attr("opacity", k === "neither" ? .45 : .9);
      if (share >= .09) text(g, x(start + share / 2), yy + 15, `${Math.round(share * 100)}%`, "chart-label", "middle").style("font-size", "10px").style("fill", k === "neither" ? "var(--cp-text)" : "var(--cp-accent-fg)");
      start += share;
    });
    expectedCuts.forEach(cut => g.append("line").attr("x1", x(cut)).attr("x2", x(cut)).attr("y1", yy - 1).attr("y2", yy + 23).attr("stroke", "var(--cp-text)").attr("stroke-width", 1.2));
    interactive(g, d => `${SP_LAYER_SHORT[d.layer] || d.layer}: five nearest designs from other runs\n${keys.map(([k, label]) => `${label}: ${Math.round(d.v.shares[k] * 100)}% (expected ${Math.round(dw.expected[k] * 100)}%; mean distance ${d.v.relative[k].toFixed(2)}× “neither”)`).join("\n")}`);
  });
  const axisY = 20 + order.length * rowH + 6;
  bottomAxis(svg, x, axisY, 5, d3.format(".0%"));
  const legend = clear($("#xo-fingerprint-legend"));
  keys.forEach(([, label, c]) => { const s = el("span"); const i = el("i", null, "dot"); i.style.background = `var(--cp-${c})`; s.append(i, document.createTextNode(label)); legend.append(s); });
  const staticLayers = order.filter(l => l !== "behaviour");
  const designerWins = staticLayers.filter(l => dw.layers[l].shares.designer > dw.layers[l].shares.worker);
  const total = l => ({designer: dw.layers[l].shares.designer + dw.layers[l].shares.both, worker: dw.layers[l].shares.worker + dw.layers[l].shares.both});
  const expected = dw.expected.designer + dw.expected.both;
  const p = v => `${Math.round(v * 100)}%`;
  const b = dw.layers.behaviour ? total("behaviour") : null;
  $("#xo-fingerprint-note").textContent = `${dw.n} designs from ${dw.runs} runs. In ${designerWins.length} of ${staticLayers.length} static views a design's neighbours share its designer more often than its worker. With the neural code embedding, ${p(total("code").designer)} of neighbours come from the same designer and ${p(total("code").worker)} from the same worker (${p(expected)} expected for each). ` +
    (b ? `Behaviour flips: ${p(b.worker)} share the worker, ${p(b.designer)} the designer. ` : "") +
    "Designers write the same kind of design whoever will run it; the worker decides which questions it gets wrong.";
}

function renderXoFunnel() {
  const funnels = [
    ["DROP-hard v1", [[7772, "DROP dev questions not used by earlier campaigns"], [1124, "failed by held-out GPT-5.6 Luna format-CoT in both runs (mean F1 below 1.0)"], [807, "kept by a held-out GPT-6.1 Sol audit of each answer key"], [428, "sampled: 128 validation, 300 test"]]],
    ["ARC-hard v2", [[400, "ARC-AGI-1 public evaluation tasks"], [101, "one test pair, every grid at most 12 × 12"], [101, "relabelled: colour permutation + one of 8 rotations/reflections"], [101, "30 validation, 71 test, two passes each"]]],
  ];
  const rowH = 22;
  const {svg, width} = chart("#xo-funnel", funnels.reduce((n, [, steps]) => n + steps.length * rowH + 26, 0) + 6, 380);
  let yy = 4;
  funnels.forEach(([label, steps]) => {
    yy += 14;
    text(svg, 0, yy, label.toUpperCase(), "group-label");
    yy += 6;
    const x = d3.scaleLinear().domain([0, steps[0][0]]).range([0, width * .42]);
    steps.forEach(([n, desc], i) => {
      const g = svg.append("g");
      g.append("rect").attr("x", 0).attr("y", yy + 2).attr("height", rowH - 6).attr("width", Math.max(3, x(n))).attr("rx", 3).attr("fill", "var(--cp-accent)").attr("opacity", .25 + .2 * i);
      text(g, Math.max(3, x(n)) + 6, yy + 14, `${d3.format(",")(n)} · ${desc}`, "chart-label").style("font-size", "11px");
      yy += rowH;
    });
  });
  const rows = XO.screen;
  const {svg: s2, width: w2} = chart("#xo-screen", 40 + rows.length * 34 + 34, 380);
  const x = d3.scaleLinear().domain([0, 100]).range([130, w2 - 16]);
  const bottom = 30 + rows.length * 34;
  s2.append("rect").attr("x", x(85)).attr("width", x(100) - x(85)).attr("y", 18).attr("height", bottom - 18).attr("fill", "var(--cp-danger)").attr("opacity", .1);
  text(s2, x(92.5), 14, "saturated", "muted-label", "middle");
  xGrid(s2, x, bottom, 18, 5);
  rows.forEach((r, i) => {
    const yy = 36 + i * 34, floor = r.split === "drop" ? 25 : 10;
    const g = s2.append("g").datum(r);
    text(g, 122, yy + 4, `${XO_SPLIT[r.split]} · ${XO_SHORT[r.worker]}`, "chart-label", "end");
    g.append("line").attr("x1", x(floor)).attr("x2", x(floor)).attr("y1", yy - 9).attr("y2", yy + 9).attr("stroke", "var(--cp-text-muted)").attr("stroke-dasharray", "2 2");
    g.append("line").attr("x1", x(r.cot)).attr("x2", x(r.bestValue)).attr("y1", yy).attr("y2", yy).attr("stroke", "var(--cp-border-strong)").attr("stroke-width", 2);
    g.append("circle").attr("cx", x(r.cot)).attr("cy", yy).attr("r", 5).attr("fill", "var(--cp-surface)").attr("stroke", "var(--cp-text-muted)").attr("stroke-width", 1.5);
    g.append("circle").attr("cx", x(r.bestValue)).attr("cy", yy).attr("r", 5.5).attr("fill", "var(--cp-success)");
    text(g, x(r.cot) - 9, yy + 4, `${r.best.replace(" (5 passes)", "").replace("Chain-of-Thought, minimal answer format", "format-CoT").replace(" (Reflexion)", "")} ${pct(r.bestValue)}`, "muted-label", "end");
    interactive(g, d => `${XO_SPLIT[d.split]} · ${XO_NAME[d.worker]} worker, validation\nCoT ${pct(d.cot)} (floor ${d.split === "drop" ? 25 : 10}%) · best fixed agent ${d.best} ${pct(d.bestValue)}\nVerdict: ${d.verdict}`);
  });
  bottomAxis(s2, x, bottom, 5, d => `${d}%`);
  text(s2, (130 + w2) / 2, bottom + 30, "Validation score: ○ CoT, ● best fixed agent; dotted tick = CoT floor", "muted-label", "middle");
}

function renderXoAttribution() {
  const rows = XO.attribution.map(a => ({...a, s: XO.searches.find(s => s.cell === a.sourceCell)}));
  const rowH = 30;
  const {svg, width} = chart("#xo-attrib", 20 + rows.length * rowH + 44, 380);
  const x = d3.scaleLinear().domain([0, 100]).range([200, width - 80]);
  const bottom = 16 + rows.length * rowH;
  xGrid(svg, x, bottom, 8, 5);
  rows.forEach((r, i) => {
    const yy = 24 + i * rowH, g = svg.append("g").datum(r);
    wrapLines(r.name, 30, 1).forEach(line => text(g, 192, yy + 1, line, "chart-label", "end"));
    text(g, 192, yy + 13, `${xoLabel(r.s)} · ${r.s.rep}`, "muted-label", "end");
    g.append("line").attr("x1", x(0)).attr("x2", x(r.s.test)).attr("y1", yy + 3).attr("y2", yy + 3).attr("stroke", "var(--cp-border-strong)").attr("stroke-width", 2);
    g.append("circle").attr("cx", x(r.s.test)).attr("cy", yy + 3).attr("r", 5.5).attr("fill", xoFill(r.s.designer));
    g.append("circle").attr("cx", x(r.score)).attr("cy", yy + 3).attr("r", 5.5).attr("fill", "var(--cp-surface)").attr("stroke", "var(--cp-danger)").attr("stroke-width", 2);
    const kind = Object.keys(r.kinds)[0]?.replace("_", " ") || "";
    text(g, width - 2, yy + 7, `0/${r.runs} · ${kind}`, "muted-label", "end");
    interactive(g, d => `${d.name}\n${xoLabel(d.s)} · rep ${d.s.rep}\nwith the worker: ${pct(d.s.test)} at ${d.s.calls} worker calls per task run\nwithout: ${pct(d.score)} on ${d.runs} runs, ${d.crashed} crashed; every answer “${Object.keys(d.kinds).join(", ")}”`, d => openDesign(xoSelected(d.s).id));
  });
  bottomAxis(svg, x, bottom, 5, d => `${d}%`);
  text(svg, (200 + width - 80) / 2, bottom + 32, "Test accuracy: ● with the worker, ○ worker disabled", "muted-label", "middle");
}

function renderXoOps() {
  const ops = XO.ops;
  const series = [["ok:gpt-6-luna", "GPT-6 Luna worker", "success"], ["ok:claude-sonnet-5.5", "Claude Sonnet 5.5 worker", "accent"], ["ok:gpt-5.6-luna", "GPT-5.6 Luna (DROP-hard pool)", "link"],
    ["ok:designer", "Designers", "warning"], ["ok:void", "Voided waves", "border-strong"], ["ok:claude-haiku-5.5", "Haiku worker (smoke)", "text-muted"]];
  const bins = ops.bins.map((b, i) => ({t: ops.t0 + i * ops.bin, ...b, errors: Object.entries(b).filter(([k]) => k.startsWith("err:")).reduce((n, [, v]) => n + v, 0)}));
  const stack = d3.stack().keys(series.map(s => s[0])).value((d, k) => d[k] || 0)(bins);
  const {svg, width, height} = chart("#xo-ops", 260, 560);
  const t0 = ops.t0, t1 = ops.t0 + bins.length * ops.bin;
  const x = d3.scaleLinear().domain([t0, t1]).range([52, width - 12]);
  const y = d3.scaleLinear().domain([0, d3.max(stack[stack.length - 1], d => d[1]) * 1.08]).nice().range([height - 40, 14]);
  // Failure periods come from the ledgers: half-hours in which at least 90% of calls failed,
  // joined across quiet half-hours (the gateway backs off between retries).
  const failing = [];
  let open = null;
  bins.forEach(b => {
    const ok = series.reduce((n, [k]) => n + (b[k] || 0), 0);
    if (b.errors >= 10 && b.errors >= 0.9 * (b.errors + ok)) {
      if (open) { open.to = b.t + ops.bin; open.errors += b.errors; } else { open = {from: b.t, to: b.t + ops.bin, errors: b.errors}; failing.push(open); }
    } else if (ok + b.errors > 20) open = null;
  });
  const fatal = bins.find(b => b["err:fatal"]);
  const events = [
    {from: Date.parse("2026-11-24T14:18:00+01:00") / 1000, label: "Copilot login expired", note: "Run log: BLOCKED until re-login; the first wave was voided (plan Amendments 1–2)"},
    ...(fatal ? [{from: fatal.t, label: "Sonnet cells halt", note: "First “400 The requested model is not supported” replies; the Sonnet searches resumed from their archives"}] : []),
    {from: Date.parse("2026-11-26T16:51:00+01:00") / 1000, label: "Last ARC-hard search ends", note: "16:51; the worker-free attribution ran at 21:11 (0 credits)"},
  ];
  failing.filter(f => f.to - f.from >= 2 * ops.bin).forEach(f => {
    const g = svg.append("g").datum(f);
    g.append("rect").attr("x", x(f.from)).attr("width", x(f.to) - x(f.from)).attr("y", 14).attr("height", height - 54).attr("fill", "var(--cp-danger)").attr("opacity", .1);
    text(g, x(f.from) + 4, 38, "calls failing", "muted-label").style("fill", "var(--cp-danger)");
    interactive(g, d => `${xoTime(d.from)}–${xoTime(d.to, false)}: at least 90% of calls failed in every half-hour
${d3.format(",")(d.errors)} failed calls, mostly the service not responding; the gateway kept retrying
The run log records an outage on 25 November (~14:00–17:30)`);
  });
  yGrid(svg, y, 52, width - 12, 4);
  leftAxis(svg, y, 52, 4, d3.format("~s"));
  svg.append("g").selectAll("path").data(stack).join("path").attr("fill", (d, i) => `var(--cp-${series[i][2]})`).attr("opacity", .85)
    .attr("d", d3.area().x((d, i) => x(bins[i].t + ops.bin / 2)).y0(d => y(d[0])).y1(d => y(d[1])).curve(d3.curveStepAfter));
  svg.append("path").datum(bins).attr("fill", "none").attr("stroke", "var(--cp-danger)").attr("stroke-width", 1.6)
    .attr("d", d3.line().x(b => x(b.t + ops.bin / 2)).y(b => y(b.errors)).curve(d3.curveStepAfter));
  events.forEach(e => {
    const g = svg.append("g").datum(e);
    g.append("line").attr("x1", x(e.from)).attr("x2", x(e.from)).attr("y1", 14).attr("y2", height - 40).attr("stroke", "var(--cp-text-muted)").attr("stroke-dasharray", "3 3");
    const right = x(e.from) > width - 170;
    text(g, x(e.from) + (right ? -4 : 4), 24, e.label, "muted-label", right ? "end" : "start");
    interactive(g, d => `${d.label} · ${xoTime(d.from)}${d.to ? `–${xoTime(d.to, false)}` : ""}\n${d.note}`);
  });
  const ticks = d3.range(Math.ceil(t0 / 21600) * 21600, t1, 21600);
  svg.append("g").attr("class", "axis").attr("transform", `translate(0,${height - 40})`).call(d3.axisBottom(x).tickValues(ticks).tickFormat(t => xoTime(t)).tickSize(4).tickPadding(7))
    .selectAll("text").style("font-size", "10px");
  text(svg, 0, 10, "Calls / 30 min", "muted-label");
  const hover = svg.append("g").selectAll("rect").data(bins).join("rect").attr("x", b => x(b.t)).attr("width", Math.max(1, x(t0 + ops.bin) - x(t0))).attr("y", 14).attr("height", height - 54).attr("fill", "transparent");
  interactive(hover, b => `${xoTime(b.t)}–${xoTime(b.t + ops.bin, false)}\n${series.map(([k, label]) => b[k] ? `${label}: ${d3.format(",")(b[k])}` : null).filter(Boolean).join("\n") || "No calls"}\nFailed calls: ${d3.format(",")(b.errors)} · credits ${d3.format(",.0f")(b.credits)}`);
  const legend = clear($("#xo-ops-legend"));
  series.forEach(([, label, c]) => { const s = el("span"); const i = el("i", null, "dot"); i.style.background = `var(--cp-${c})`; s.append(i, document.createTextNode(label)); legend.append(s); });
  { const s = el("span"); s.append(el("i", null, "line-key"), document.createTextNode("Failed calls (red line)")); legend.append(s); }
  // When each search designed (solid) and tested (light).
  const cells = new Map(ops.cells.map(c => [c.cell, c]));
  const runs = [...XO.searches, ...["drop", "arc"].map(sp => ({...XO.random[sp], designer: "random", worker: "luna", rep: "", split: sp}))]
    .map(s => ({s, c: cells.get(s.cell)})).filter(r => r.c).sort((a, b) => a.c.start - b.c.start);
  const rowH = 13;
  const {svg: g2, width: w2} = chart("#xo-gantt", 18 + runs.length * rowH + 10, 560);
  const x2 = d3.scaleLinear().domain([t0, t1]).range([52, w2 - 12]);
  text(g2, 0, 10, "SEARCHES · SOLID: DESIGNING · LIGHT: TESTING · COLOUR: DESIGNER", "group-label");
  runs.forEach(({s, c}, i) => {
    const yy = 18 + i * rowH;
    const g = g2.append("g").datum({s, c});
    const designEnd = c.lastMeta || c.start;
    text(g, x2(c.start) - 4, yy + 8, s.designer === "random" ? `Random · ${XO_SPLIT[s.split]}` : `${xoLabel(s)} · ${s.rep} · ${XO_SPLIT[s.split]}`, "muted-label", "end").style("font-size", "9px");
    g.append("rect").attr("x", x2(c.start)).attr("width", Math.max(1, x2(designEnd) - x2(c.start))).attr("y", yy).attr("height", rowH - 3).attr("rx", 2).attr("fill", xoFill(s.designer));
    g.append("rect").attr("x", x2(designEnd)).attr("width", Math.max(0, x2(c.end) - x2(designEnd))).attr("y", yy).attr("height", rowH - 3).attr("rx", 2).attr("fill", xoFill(s.designer)).attr("opacity", .3);
    interactive(g, d => `${d.s.designer === "random" ? "Random recombination" : `${xoLabel(d.s)} · rep ${d.s.rep}`} · ${XO_SPLIT[d.s.split]}\n${xoTime(d.c.start)} → ${xoTime(d.c.end)}${d.c.lastMeta ? `\nlast designer call ${xoTime(d.c.lastMeta)}` : ""}\n${d3.format(",")(d.c.calls)} calls · ${d3.format(",.0f")(d.c.credits)} credits`);
  });
}

function renderXoCalls() {
  const n = d3.format(",");
  const name = m => ({"gpt-6-luna": "GPT-6 Luna", "claude-sonnet-5.5": "Claude Sonnet 5.5", "gpt-5.6-luna": "GPT-5.6 Luna (DROP pool)", "claude-haiku-5.5": "Claude Haiku 5.5"})[m] || m;
  makeTable("#xo-calls", ["Role · model", "Calls", "Succeeded", "Rate-limited", "Filtered", "Other errors", "Credits"],
    XO.ops.calls.map(r => [`${r.role} · ${name(r.model)}${r.role === "Worker" && r.model === "claude-haiku-5.5" ? " (smoke)" : ""}`, n(r.calls), n(r.ok), n(r.rateLimited), n(r.filtered), n(r.other), n(Math.round(r.credits))]),
    {caption: "Recounted from every call ledger of the study's reported cells."});
}

function renderXoSpend() {
  const ops = XO.ops, w = ops.byWorker;
  const parts = [["Sonnet worker cells (DROP-hard)", w.sonnetDrop, "accent"], ["Luna worker, ARC-hard", w.lunaArc, "success"], ["Luna worker, DROP-hard", w.lunaDrop, "warning"],
    ["Reference pool and smoke cells", w.other, "link"], ["Voided waves", ops.spend.void, "border-strong"], ["Probes and DROP-hard audit", ops.spend.probe, "text-muted"]];
  const budget = 200000;
  const {svg, width} = chart("#xo-spend", 64 + parts.length * 22 + 10, 360);
  const x = d3.scaleLinear().domain([0, budget]).range([0, width - 4]);
  let start = 0;
  parts.forEach(([label, v, c]) => {
    const g = svg.append("g").datum({label, v});
    g.append("rect").attr("x", x(start)).attr("y", 10).attr("width", Math.max(1, x(start + v) - x(start))).attr("height", 26).attr("fill", `var(--cp-${c})`);
    interactive(g, d => `${d.label}\n${d3.format(",")(Math.round(d.v))} credits (${(100 * d.v / ops.total).toFixed(0)}% of the study)`);
    start += v;
  });
  svg.append("rect").attr("x", x(start)).attr("y", 10).attr("width", x(budget) - x(start)).attr("height", 26).attr("fill", "var(--cp-surface-soft)").attr("stroke", "var(--cp-border)");
  text(svg, x(budget) - 4, 28, `unspent of ${d3.format(",")(budget)}`, "muted-label", "end");
  parts.forEach(([label, v, c], i) => {
    const yy = 58 + i * 22;
    svg.append("rect").attr("x", 0).attr("y", yy - 9).attr("width", 10).attr("height", 10).attr("rx", 2).attr("fill", `var(--cp-${c})`);
    text(svg, 16, yy, label, "chart-label");
    text(svg, width - 4, yy, `${d3.format(",")(Math.round(v))} · ${(100 * v / ops.total).toFixed(0)}%`, "muted-label", "end");
  });
  const designer = d => d3.extent(XO.searches.filter(s => s.designer === d && s.split === "drop"), s => s.designerCredits);
  const sd = designer("sonnet"), hd = designer("haiku"), ld = designer("luna");
  $("#xo-spend-note").textContent = `${d3.format(",")(Math.round(ops.total))} credits, ${(100 * ops.total / budget).toFixed(0)}% of the 200,000 budget. Most of it bought Sonnet worker calls. As a designer on DROP-hard, Sonnet cost ${Math.round(sd[0])}–${Math.round(sd[1])} credits per search, Haiku ${Math.round(hd[0])}–${Math.round(hd[1])} and Luna ${Math.round(ld[0])}–${Math.round(ld[1])}.`;
}

function renderXoCaveats() {
  const items = [
    ["DIHEDRAL CAVEAT", "The best design may partly undo the relabelling.", "ARC-hard v2 relabels each task with one of the eight rotations and reflections. Dihedral-Frame Equivariant Synthesis tries all eight frames, so one of them shows the worker the task in its published orientation (colours still permuted). Part of its 92.3% may be recall; a control withholding the inverse frame would separate the two.", "xover.dihedral"],
    ["THE PLATFORM CHANGED", "Haiku could not be a worker.", "Copilot began withholding every Claude Haiku 5.5 reply that asks for JSON, so GPT-6 Luna replaced it as the weaker worker, and Sonnet worked on DROP-hard only (ARC calls cost about 6.6 credits). Each Sonnet request made two billed calls. The changes are registered as plan amendments.", "xplan.amendments"],
    ["COMPARABLE WITHIN THE STUDY", "The splits are new and filtered.", "DROP-hard keeps questions a held-out model failed and an auditor accepted, so it is harder by construction. Scores do not compare with stock DROP or ARC, nor with the open-model panels.", "xover.splits"],
    ["NOISE", "Intervals resample questions, not runs.", "Re-running one-call references moves them by up to 3 F1 on DROP-hard and up to 7 points on ARC-hard; replicates of one setup differ by up to 9 points. Two replicates per cell are a small sample.", "xover.arc"],
  ];
  const host = clear($("#xo-caveats"));
  items.forEach(([q, h, p, ref]) => {
    const item = el("div", null, "insight");
    item.append(el("span", q, "q"), el("h3", h), el("p", p));
    sourceButton(item, ref, "Source");
    host.append(item);
  });
}
