// ---- 02 Seven questions: campaign synthesis ------------------------------------------
const qState = {q3Task: "mmlu", q3Size: "total", q4Task: "mmlu", q4Metric: "test"};
const Q_GROUP_SHORT = {
  "MMLU · Mistral-7B worker": ["MMLU · Mistral-7B", "vs CoT-SC, same cell"], "MGSM · Qwen3-30B-A3B worker": ["MGSM · Qwen3-30B-A3B", "vs LLM Debate, same cell"],
  "DROP · Mistral-7B worker": ["DROP · Mistral-7B", "vs pooled CoT-SC"], "ARC · Phi-4 worker": ["ARC · Phi-4", "vs pooled Quality-Diversity"],
  "Copilot DROP · Claude Haiku 5.5 worker": ["Stock DROP · Haiku", "vs format-CoT"], "Copilot DROP · GPT-6 Luna worker": ["Stock DROP · Luna", "vs format-CoT"],
  "Crossover DROP-hard · GPT-6 Luna worker": ["DROP-hard · Luna", "vs format-CoT"], "Crossover DROP-hard · Claude Sonnet 5.5 worker": ["DROP-hard · Sonnet", "vs format-CoT"],
  "Crossover ARC-hard v2 · GPT-6 Luna worker": ["ARC-hard v2 · Luna", "vs best seed (Self-Refine)"],
};
function rankAverage(values) {
  const order = values.map((v, i) => [v, i]).sort((a, b) => a[0] - b[0]);
  const ranks = Array(values.length);
  for (let i = 0; i < order.length;) {
    let j = i;
    while (j + 1 < order.length && order[j + 1][0] === order[i][0]) j++;
    for (let k = i; k <= j; k++) ranks[order[k][1]] = (i + j) / 2 + 1;
    i = j + 1;
  }
  return ranks;
}
function spearman(a, b) {
  const ra = rankAverage(a), rb = rankAverage(b), ma = d3.mean(ra), mb = d3.mean(rb);
  let num = 0, da = 0, db = 0;
  ra.forEach((x, i) => { num += (x - ma) * (rb[i] - mb); da += (x - ma) ** 2; db += (rb[i] - mb) ** 2; });
  return num / Math.sqrt(da * db);
}
const rho = v => `${v >= 0 ? "+" : "−"}${Math.abs(v).toFixed(2)}`;
function openPanelCells(exp) { return DATA.panels[exp].cells.filter(c => c.test != null && DESIGNER[c.designer]?.totalB != null); }
function qShare(c) { return c.aboveSeedMean[0] / c.aboveSeedMean[1]; }

function renderQuestions() {
  const nav = clear($("#q-nav")), host = clear($("#q-cards"));
  const xs = DATA.crossover.searches, xe = DATA.crossover.effects;
  const strong = overviewRows("strongest").filter(r => r.style !== "control" && r.value);
  const arc = xs.filter(s => s.split === "arc");
  const sonnetSelf = xs.filter(s => s.split === "drop" && s.designer === "sonnet" && s.worker === "sonnet");
  const lunaOnDrop = xs.filter(s => s.split === "drop" && s.worker === "luna" && s.designer !== "luna");
  const spread = d3.max([["drop", "luna"], ["drop", "sonnet"], ["arc", "luna"]].flatMap(([sp, w]) => ["sonnet", "haiku", "luna"].map(d => {
    const r = xs.filter(s => s.split === sp && s.worker === w && s.designer === d);
    return r.length === 2 ? Math.abs(r[0].test - r[1].test) : 0;
  })));
  const fc = DATA.crossover.references.drop;
  const fcOf = w => fc[w].agents.find(a => /minimal answer format/.test(a.name));
  const cmp = (split, worker, a, b) => xoCompare(split, worker, a, b);
  const open = ["mmlu", "mgsm"].map(e => ({e, cells: openPanelCells(e)}));
  const sizeRho = (e, key) => spearman(openPanelCells(e).map(c => DESIGNER[c.designer][key]), openPanelCells(e).map(c => c.test));
  const lb = DATA.leaderboard.open;
  const lbRho = (e, metric) => { const cells = DATA.panels[e].cells.filter(c => lb.includes(c.designer)); return spearman(cells.map(c => -lb.indexOf(c.designer)), cells.map(c => metric === "test" ? c.test : qShare(c))); };
  const plain = DATA.copilot.plain;
  const formatGain = d3.extent(plain, r => r.gain.estimate);
  const controlA = DATA.controls.a.contrasts;
  const nativeCot = DATA.controls.b.rows.find(r => r.agent === COT);
  const questions = [
    {n: 1, title: "Does searching for a specialised agent beat standard methods reliably?", verdict: ["No. Only with headroom, and not reliably", "no"],
      answer: `Against the strongest control in each experiment, ${strong.filter(r => above(r.value)).length} of ${strong.length} searches have an interval above zero. Wins cluster where there is headroom that code can use: ARC with Phi-4, DROP-hard with a Sonnet designer and worker, and ARC-hard v2.`,
      bullets: [`Saturated or knowledge-heavy tasks: 0 of 8 open designers beat CoT-SC on MMLU, 0 of 8 beat Debate on MGSM, and no Copilot search on stock DROP beats one call of format-CoT.`,
        `DROP-hard: only Sonnet designing for itself beats format-CoT in both replicates (${sonnetSelf.map(s => signed(s.vsControl.estimate)).join(", ")}), at 5–10× the credits.`,
        `ARC-hard v2: every search beats one call by ${Math.floor(d3.min(arc, s => s.vsControl.estimate))}–${Math.round(d3.max(arc, s => s.vsControl.estimate))} points, but only ${arc.filter(s => above(s.vsBestSeed)).length} of 6 beat the best multi-call seed.`,
        `Reliability is poor: two runs of the same setup differ by up to ${fmt(spread)} points, and validation often misses the best tested design.`],
      ref: "assess.q1", draw: drawQ1},
    {n: 2, title: "Which matters more: the designer or the worker?", verdict: ["The worker, by about 2.5×", "mixed"],
      answer: `In the clean 2 × 2 on DROP-hard, upgrading the worker adds ${interval(xe.worker)} F1 and upgrading the designer ${interval(xe.designer)}. On open models, swapping the worker moves scores by tens of points; swapping between working designers by a few.`,
      bullets: [`The designer effect sits on the strong worker (interaction ${interval(xe.interaction)}): Sonnet over Haiku adds ${signed(-cmp("drop", "sonnet", "haiku", "sonnet").estimate)} on the Sonnet worker and ${signed(cmp("drop", "luna", "sonnet", "haiku").estimate)} on Luna.`,
        `GPT-6 Luna's best searched design (${pct(d3.max(lunaOnDrop, s => s.test))}) stays below one call of Sonnet with format-CoT (${pct(fcOf("sonnet").run)}).`,
        "The designer still decides failure modes: Nemotron-Nano's answer-first designs collapse on MGSM, and GPT-6 Luna rarely writes DROP's answer format."],
      ref: "assess.q2", draw: drawQ2},
    {n: 3, title: "Does the size of the designer or of the worker matter more?", verdict: ["Worker capability; designer size does not predict", "mixed"],
      answer: `Across the eight open designers, total parameters do not track the selected design's test score (Spearman ${rho(sizeRho("mmlu", "totalB"))} MMLU, ${rho(sizeRho("mgsm", "totalB"))} MGSM; active parameters ${rho(sizeRho("mmlu", "activeB"))}, ${rho(sizeRho("mgsm", "activeB"))}). The 117–121B designers do not beat the 27–35B Qwen3.5 pair.`,
      bullets: ["For workers, reasoning training beats dense size: on native ARC CoT, 3.5B-active reasoning MoEs score 57–65% against 11% for the 14.7B non-reasoning Phi-4, and Qwen3.5-27B reaches 90%.",
        `On Copilot (price tier as a size proxy), the bigger worker adds ${signed(xe.worker.estimate)} on DROP-hard; the bigger designer ${signed(xe.designer.estimate)} at 50–70× the designer spend.`,
        "Training generation predicts better than parameter count in both roles. n = 8 designers per panel: these correlations are descriptive."],
      ref: "assess.q3", draw: drawQ3},
    {n: 4, title: "Do designer results follow public leaderboard rankings?", verdict: ["Moderately, with task-specific inversions", "mixed"],
      answer: `Rank by the Artificial Analysis Intelligence Index tracks the selected design's test score at Spearman ${rho(lbRho("mmlu", "test"))} (MMLU) and ${rho(lbRho("mgsm", "test"))} (MGSM), and the share of designs above the seed mean at ${rho(lbRho("mmlu", "share"))} and ${rho(lbRho("mgsm", "share"))}: far better than parameter count, but n = 8.`,
      bullets: ["Inversions come from schema habits, not general ability: Nemotron-Nano ranks above Qwen3-14B yet collapses on MGSM by answering first.",
        `Copilot: the index orders Sonnet (${DATA.leaderboard.copilot.sonnet}) > Haiku (${DATA.leaderboard.copilot.haiku}) > Luna (${DATA.leaderboard.copilot.luna}). DROP-hard follows it; on ARC-hard v2 Luna (${pct(xoMean("arc", "luna", "luna"))} mean) beats Haiku (${pct(xoMean("arc", "haiku", "luna"))}), matching Luna's lead on agentic sub-benchmarks cited in the assessment.`],
      ref: "assess.q4", draw: drawQ4},
    {n: 5, title: "Should the designer be bigger, smaller, the same family, or the worker itself?", verdict: ["Match the worker's tier; family and self-design do not matter", "mixed"],
      answer: "No single rule holds. The evidence points to capability matching: for a weak worker a lightweight designer is enough; for a strong worker a lightweight designer falls short.",
      bullets: [`Bigger than the worker is not needed: for Luna on DROP-hard, Haiku ties Sonnet (${interval(cmp("drop", "luna", "sonnet", "haiku"))}) at about 1/60 of the designer credits; on ARC-hard Luna ties Sonnet.`,
        `Smaller fails a strong worker: Haiku designing for Sonnet falls ${interval(cmp("drop", "sonnet", "haiku", "sonnet"))} behind Sonnet designing for itself.`,
        `Self-design has no intrinsic advantage: Luna for itself trails the Claude designers on DROP-hard by ${fmt(-cmp("drop", "luna", "luna", "haiku").estimate)}–${fmt(-cmp("drop", "luna", "luna", "sonnet").estimate)} F1. Cross-family pairs (Claude for GPT, Qwen for Mistral and Phi-4) work well.`],
      ref: "assess.q5", draw: drawQ5},
    {n: 6, title: "Do open models and Copilot models contradict each other anywhere?", verdict: ["No: divergences trace to worker capability and platform", "yes"],
      answer: "The core conclusions agree across both arms: answer format explains large apparent gaps, hand-designed seeds add little on reasoning models, real algorithmic wins appear on unsaturated ARC, and re-run noise is large. Three apparent divergences have mundane causes.",
      bullets: ["Seeds on native-reasoning workers: a mean of −0.1 across the 72 Copilot seed results and −0.2 for native MGSM Debate.",
        "Platform behaviour is part of the result: Opus rejecting worker prompts, Haiku's JSON replies withheld, Sonnet's hidden billed pre-call, vLLM context overflows and 4k-JSON truncation."],
      ref: "assess.q6", draw: drawQ6},
    {n: 7, title: "Does benchmark saturation play a role?", verdict: ["Yes, centrally", "yes"],
      answer: "Three of the four classic ADAS domains are near the ceiling for modern models. Saturation hides real effects and lets artefacts pose as scaffold gains; removing it changed the outcomes at once.",
      bullets: [`Ceiling compression: on stock DROP, bigger workers, more effort or 30 generations all hit the same ~95 F1 wall.`,
        `Artificial headroom: 4k-JSON truncation created +17 to +28 point "scaffold gains" on open ARC that vanished with native reasoning (MGSM native CoT ${pct(nativeCot.testNative)}); a format mismatch created +${fmt(formatGain[0])} to +${fmt(formatGain[1])} F1 "ADAS gains" on stock DROP that one line matched.`,
        `With headroom: DROP-hard gave the first clear win over format-CoT and exposed the designer × worker interaction; ARC-hard v2 gave +11 to +20 over one call.`],
      ref: "assess.q7", draw: drawQ7},
  ];
  questions.forEach(q => {
    const link = el("a");
    link.href = `#q${q.n}`;
    link.append(el("b", `Q${q.n}`), document.createTextNode(q.verdict[0].split(/[.:;](?:\s|$)/)[0]));
    link.addEventListener("click", event => { event.preventDefault(); $(`#q${q.n}`)?.scrollIntoView({behavior: "smooth", block: "start"}); });
    nav.append(link);
    const card = el("article", null, "card qcard");
    card.id = `q${q.n}`;
    const left = el("div"), right = el("div");
    left.append(el("div", `QUESTION ${q.n}`, "qnum"), el("h3", q.title), el("span", q.verdict[0], `verdict ${q.verdict[1]}`), el("p", q.answer));
    const list = el("ul");
    q.bullets.forEach(b => list.append(el("li", b)));
    left.append(list);
    sourceButton(left, q.ref, "Assessment, this question");
    card.append(left, right);
    host.append(card);
    q.draw(right);
  });
}

function qChartHost(parent, id, title, note) {
  if (title) parent.append(el("h3", title));
  const controls = el("div", null, "controls");
  controls.style.marginBottom = "8px";
  parent.append(controls);
  const div = el("div", null, "chart");
  div.id = id;
  parent.append(div);
  const foot = el("p", note || "", "footnote");
  parent.append(foot);
  return {controls, div, foot};
}
function qLegend(parent, items) {
  const legend = el("div", null, "legend");
  items.forEach(([label, fill, shape]) => {
    const s = el("span"), i = el("i", null, "dot");
    i.style.background = fill;
    if (shape === "square") i.style.borderRadius = "2px";
    s.append(i, document.createTextNode(label));
    legend.append(s);
  });
  parent.insertBefore(legend, parent.querySelector(".footnote"));
}
function qToggle(container, options, current, onChange) {
  const box = el("div", null, "segmented");
  options.forEach(([value, label]) => {
    const b = el("button", label);
    b.setAttribute("aria-pressed", String(value === current));
    b.onclick = () => { [...box.children].forEach(c => c.setAttribute("aria-pressed", String(c === b))); onChange(value); };
    box.append(b);
  });
  container.append(box);
}

function drawQ1(parent) {
  const {div, foot} = qChartHost(parent, "q1-chart", "Searches against the strongest control", "");
  const rows = d3.groups(overviewRows("strongest").filter(r => r.style !== "control" && r.value), r => r.group).map(([group, list]) => ({
    group, label: Q_GROUP_SHORT[group]?.[0] || group, ref: Q_GROUP_SHORT[group]?.[1] || "", n: list.length,
    better: list.filter(r => above(r.value)).length, worse: list.filter(r => below(r.value)).length,
    lo: d3.min(list, r => r.value.estimate), hi: d3.max(list, r => r.value.estimate)}));
  const arc = DATA.crossover.searches.filter(s => s.split === "arc");
  rows.push({group: "arc-one-call", label: "ARC-hard v2 · Luna", ref: "vs one call (code CoT)", n: arc.length,
    better: arc.filter(s => above(s.vsControl)).length, worse: arc.filter(s => below(s.vsControl)).length,
    lo: d3.min(arc, s => s.vsControl.estimate), hi: d3.max(arc, s => s.vsControl.estimate)});
  const rowH = 34;
  const {svg, width} = chart(div, 20 + rows.length * rowH + 30, 380);
  const maxN = d3.max(rows, r => r.n);
  const x = d3.scaleLinear().domain([0, maxN]).range([170, width - 120]);
  rows.forEach((r, i) => {
    const yy = 16 + i * rowH, g = svg.append("g").datum(r);
    text(g, 162, yy + 8, r.label, "chart-label", "end");
    text(g, 162, yy + 21, r.ref, "muted-label", "end").style("font-size", "10px");
    let start = 0;
    [["better", "success"], ["level", "border-strong"], ["worse", "danger"]].forEach(([k, c]) => {
      const v = k === "level" ? r.n - r.better - r.worse : r[k];
      if (v > 0) {
        g.append("rect").attr("x", x(start)).attr("y", yy + 2).attr("width", x(start + v) - x(start) - 1.5).attr("height", 18).attr("rx", 3).attr("fill", `var(--cp-${c})`).attr("opacity", k === "level" ? .5 : .9);
        if (x(start + v) - x(start) > 16) text(g, (x(start) + x(start + v)) / 2, yy + 15, String(v), "chart-label", "middle").style("font-size", "10px").style("fill", k === "level" ? "var(--cp-text)" : "var(--cp-accent-fg)");
      }
      start += v;
    });
    text(g, width - 2, yy + 15, `${signed(r.lo)} to ${signed(r.hi)}`, "muted-label", "end");
    interactive(g, d => `${d.label} · ${d.ref}\n${d.better} of ${d.n} searches above, ${d.worse} below, ${d.n - d.better - d.worse} level\nestimates ${signed(d.lo)} to ${signed(d.hi)} points`);
  });
  foot.textContent = "Number of searches by where the selected design's 95% paired-bootstrap interval against the reference lies; right, the range of estimates (points). The crossover splits are harder by construction; read each row on its own.";
  qLegend(parent, [["Interval above 0", "var(--cp-success)", "square"], ["Includes 0", "var(--cp-border-strong)", "square"], ["Below 0", "var(--cp-danger)", "square"]]);
}

function drawQ2(parent) {
  const {div, foot} = qChartHost(parent, "q2-chart", "Swap the worker or swap the designer", "");
  const workers = DATA.reported.workers.rows, panels = DATA.panels;
  const span = values => { const v = values.filter(x => x != null); return d3.max(v) - d3.min(v); };
  const mgsmCells = panels.mgsm.cells.filter(c => c.test != null);
  const rows = [
    {label: "MMLU", sub: "CoT across 5 workers · selections across 8 designers", worker: span(workers.map(w => w.mmluCot)), designer: span(panels.mmlu.cells.map(c => c.test))},
    {label: "MGSM", sub: "CoT across 6 workers · 7 designers (Nemotron-Nano's broken designs excluded)", worker: span(workers.map(w => w.mgsmCot)), designer: span(mgsmCells.filter(c => c.designer !== "nano").map(c => c.test))},
    {label: "ARC", sub: "native CoT across 4 workers · selections across 3 designers (Phi-4)", worker: span(DATA.reported.arcNative.rows.map(r => r.cot)), designer: span(panels.arc.cells.map(c => c.test))},
    {label: "DROP-hard 2 × 2", sub: "Sonnet minus Luna working · Sonnet minus Haiku designing (95% CI)", worker: DATA.crossover.effects.worker.estimate, designer: DATA.crossover.effects.designer.estimate,
      wCI: DATA.crossover.effects.worker, dCI: DATA.crossover.effects.designer},
  ];
  const rowH = 52;
  const {svg, width} = chart(div, 16 + rows.length * rowH + 34, 380);
  const x = d3.scaleLinear().domain([0, d3.max(rows, r => Math.max(r.worker, r.designer)) * 1.08]).nice().range([110, width - 40]);
  const bottom = 12 + rows.length * rowH;
  xGrid(svg, x, bottom, 8, 5);
  rows.forEach((r, i) => {
    const yy = 14 + i * rowH, g = svg.append("g").datum(r);
    text(g, 102, yy + 14, r.label, "chart-label", "end");
    [["worker", "accent", 0], ["designer", "link", 18]].forEach(([k, c, dy]) => {
      g.append("rect").attr("x", x(0)).attr("y", yy + dy).attr("width", x(r[k]) - x(0)).attr("height", 14).attr("rx", 3).attr("fill", `var(--cp-${c})`);
      const ci = k === "worker" ? r.wCI : r.dCI;
      text(g, x(Math.max(r[k], ci ? ci.high : 0)) + 5, yy + dy + 11, fmt(r[k]), "muted-label");
      if (ci) g.append("line").attr("x1", x(ci.low)).attr("x2", x(ci.high)).attr("y1", yy + dy + 7).attr("y2", yy + dy + 7).attr("stroke", "var(--cp-text)").attr("stroke-width", 1.4);
    });
    text(g, x(0), yy + 46, r.sub, "muted-label").style("font-size", "10px");
    interactive(g, d => `${d.label}\nswap the worker: ${fmt(d.worker)} points · swap the designer: ${fmt(d.designer)} points\n${d.sub}`);
  });
  bottomAxis(svg, x, bottom, 5);
  qLegend(parent, [["Swap the worker", "var(--cp-accent)", "square"], ["Swap the designer", "var(--cp-link)", "square"], ["95% interval (crossover)", "var(--cp-text)", "square"]]);
  foot.textContent = "Open models: span (best minus worst) of CoT across workers against the span of selected designs across designers on the same task. With Nemotron-Nano included, the MGSM designer span is " +
    `${fmt(span(mgsmCells.map(c => c.test)))} points: a broken designer habit, not designer quality.`;
}

function drawQ3(parent) {
  const {controls, div, foot} = qChartHost(parent, "q3-chart", "Designer size against the selected design's test score", "");
  qToggle(controls, [["mmlu", "MMLU"], ["mgsm", "MGSM"]], qState.q3Task, v => { qState.q3Task = v; draw(); });
  qToggle(controls, [["total", "Total parameters"], ["active", "Active parameters"]], qState.q3Size, v => { qState.q3Size = v; draw(); });
  function draw() {
    const key = qState.q3Size === "total" ? "totalB" : "activeB";
    const cells = openPanelCells(qState.q3Task);
    const {svg, width, height} = chart(div, 280, 360);
    const x = d3.scaleLog().domain([d3.min(cells, c => DESIGNER[c.designer][key]) / 1.3, d3.max(cells, c => DESIGNER[c.designer][key]) * 1.3]).range([48, width - 20]);
    const y = d3.scaleLinear().domain(d3.extent(cells, c => c.test)).nice().range([height - 40, 16]);
    yGrid(svg, y, 48, width - 20, 5);
    leftAxis(svg, y, 48, 5);
    svg.append("g").attr("class", "axis").attr("transform", `translate(0,${height - 40})`).call(d3.axisBottom(x).tickValues([2, 5, 10, 20, 50, 100, 200].filter(t => t >= x.domain()[0] && t <= x.domain()[1])).tickFormat(d => `${d}B`).tickSize(4).tickPadding(7));
    text(svg, (48 + width) / 2, height - 6, `${qState.q3Size === "total" ? "Total" : "Active"} parameters (log)`, "muted-label", "middle");
    text(svg, 0, 10, "Selected design, test %", "muted-label");
    const g = svg.append("g").selectAll("g").data(cells).join("g").attr("transform", c => `translate(${x(DESIGNER[c.designer][key])},${y(c.test)})`);
    g.append("circle").attr("r", 6).attr("fill", c => `var(--cp-${{Qwen: "accent", Nemotron: "warning", "GPT-OSS": "link"}[DESIGNER[c.designer].family] || "success"})`).attr("stroke", "var(--cp-surface)").attr("stroke-width", 1.5);
    g.append("text").attr("x", 9).attr("y", 4).attr("class", "muted-label").text(c => designerShort(c.designer));
    interactive(g, c => `${designerName(c.designer)}\n${DESIGNER[c.designer].totalB}B total · ${DESIGNER[c.designer].activeB}B active\nselected design: ${c.selectedName} · test ${pct(c.test)}`, c => openDesign(c.selected));
    const r = spearman(cells.map(c => DESIGNER[c.designer][key]), cells.map(c => c.test));
    foot.textContent = `Spearman ρ = ${rho(r)} over ${cells.length} designers (recomputed here). Colour: model family. Total and active parameters are uncorrelated across this panel, so the two views are independent tests. Click a point to open the design.`;
  }
  draw();
}

function drawQ4(parent) {
  const {controls, div, foot} = qChartHost(parent, "q4-chart", "Leaderboard rank against rank in the panel", "");
  qToggle(controls, [["mmlu", "MMLU"], ["mgsm", "MGSM"]], qState.q4Task, v => { qState.q4Task = v; draw(); });
  qToggle(controls, [["test", "Selected design on test"], ["share", "Share of designs above seed mean"]], qState.q4Metric, v => { qState.q4Metric = v; draw(); });
  const table = el("div", null, "table-wrap");
  parent.append(table);
  const lb = DATA.leaderboard;
  makeTable(table, ["Copilot designer", "AAII v5", "DROP-hard, for Luna", "ARC-hard v2, for Luna"],
    ["sonnet", "haiku", "luna"].map(d => [designerName(d), String(lb.copilot[d]), pct(xoMean("drop", d, "luna")), pct(xoMean("arc", d, "luna"))]),
    {caption: "Mean of replicates a and b. Index values as cited in the study assessment."});
  function draw() {
    const e = qState.q4Task, metric = qState.q4Metric;
    const cells = DATA.panels[e].cells.filter(c => lb.open.includes(c.designer));
    const value = c => metric === "test" ? c.test : qShare(c);
    const panelRank = new Map([...cells].sort((a, b) => value(b) - value(a)).map((c, i) => [c.designer, i + 1]));
    const rowH = 28;
    const {svg, width} = chart(div, 30 + lb.open.length * rowH, 360);
    const xl = 150, xr = width - 150;
    text(svg, xl, 12, "Intelligence index", "muted-label", "end");
    text(svg, xr, 12, metric === "test" ? `${e.toUpperCase()} selected test` : `${e.toUpperCase()} share above seed mean`, "muted-label");
    const y = rank => 30 + (rank - 1) * rowH;
    lb.open.forEach((d, i) => {
      const c = cells.find(x => x.designer === d);
      if (!c) return;
      const r = panelRank.get(d), g = svg.append("g").datum({d, c, r, i});
      const moved = r - (i + 1);
      const stroke = Math.abs(moved) <= 1 ? "var(--cp-border-strong)" : moved > 0 ? "var(--cp-danger)" : "var(--cp-success)";
      g.append("line").attr("x1", xl + 8).attr("x2", xr - 8).attr("y1", y(i + 1)).attr("y2", y(r)).attr("stroke", stroke).attr("stroke-width", 2);
      g.append("circle").attr("cx", xl + 8).attr("cy", y(i + 1)).attr("r", 4).attr("fill", stroke);
      g.append("circle").attr("cx", xr - 8).attr("cy", y(r)).attr("r", 4).attr("fill", stroke);
      text(g, xl, y(i + 1) + 4, `${i + 1}. ${designerShort(d)}`, "chart-label", "end");
      text(g, xr, y(r) + 4, `${r}. ${designerShort(d)} · ${metric === "test" ? pct(c.test) : `${Math.round(qShare(c) * 100)}%`}`, "chart-label");
      interactive(g, x => `${designerName(x.d)}\nleaderboard position ${x.i + 1} · panel rank ${x.r}\n${metric === "test" ? `selected design ${pct(x.c.test)}` : `${x.c.aboveSeedMean[0]} of ${x.c.aboveSeedMean[1]} designs above the seed mean`}`);
    });
    const r = spearman(cells.map(c => -lb.open.indexOf(c.designer)), cells.map(value));
    foot.textContent = `Spearman ρ = ${rho(r)} (recomputed). Leaderboard order as listed in the assessment (${lb.openNote}); the two “≈” pairs are kept in that order. Red lines fall more than one place, green rise.`;
  }
  draw();
}

function drawQ5(parent) {
  const {div, foot} = qChartHost(parent, "q5-chart", "Designer × worker, every cell of the crossover", "");
  const cols = [["drop", "luna", "DROP-hard", "Luna worker"], ["drop", "sonnet", "DROP-hard", "Sonnet worker"], ["arc", "luna", "ARC-hard v2", "Luna worker"]];
  const rows = ["sonnet", "haiku", "luna"];
  const refOf = (split, worker) => split === "drop" ? DATA.crossover.references.drop[worker].agents.find(a => /minimal answer format/.test(a.name)).run : DATA.crossover.references.arc.luna.agents.find(a => a.name === "Format-Explicit Code CoT").run;
  const {svg, width} = chart(div, 60 + rows.length * 62 + 40, 380);
  const left = 110, w = (width - left - 8) / cols.length;
  const shade = d3.scaleLinear().domain([-8, 0, 20]).range([color("danger"), color("surface-soft"), color("success")]).interpolate(d3.interpolateRgb).clamp(true);
  cols.forEach(([split, worker, a, b], j) => {
    text(svg, left + j * w + w / 2, 14, a, "chart-label", "middle");
    text(svg, left + j * w + w / 2, 28, `${b} · one call ${fmt(refOf(split, worker))}`, "muted-label", "middle");
  });
  rows.forEach((d, i) => {
    text(svg, left - 10, 50 + i * 62 + 30, `${designerShort(d).replace(" 5.5", "")} designs`, "chart-label", "end");
    cols.forEach(([split, worker], j) => {
      const reps = DATA.crossover.searches.filter(s => s.split === split && s.designer === d && s.worker === worker);
      const gx = left + j * w + 3, gy = 42 + i * 62;
      const g = svg.append("g").datum({d, split, worker, reps});
      if (!reps.length) {
        g.append("rect").attr("x", gx).attr("y", gy).attr("width", w - 6).attr("height", 56).attr("rx", 8).attr("fill", "var(--cp-bg-elevated)").attr("stroke", "var(--cp-border)").attr("stroke-dasharray", "3 3");
        text(g, gx + (w - 6) / 2, gy + 32, d === "haiku" ? "Haiku withheld as worker" : "not run", "muted-label", "middle");
        return;
      }
      const mean = d3.mean(reps, s => s.test), delta = mean - refOf(split, worker);
      g.append("rect").attr("x", gx).attr("y", gy).attr("width", w - 6).attr("height", 56).attr("rx", 8).attr("fill", shade(delta))
        .attr("stroke", d === worker ? "var(--cp-text)" : "var(--cp-border)").attr("stroke-width", d === worker ? 2 : 1).attr("stroke-dasharray", d === worker ? "5 3" : null);
      text(g, gx + (w - 6) / 2, gy + 26, pct(mean), "chart-label", "middle").style("font-size", "15px").style("font-weight", "600").style("fill", foregroundFor(shade(delta)));
      text(g, gx + (w - 6) / 2, gy + 44, `${signed(delta)} vs one call · ${reps.map(s => fmt(s.test)).join(" / ")}`, "muted-label", "middle").style("fill", foregroundFor(shade(delta)));
      interactive(g, x => `${designerName(x.d)} designing for ${designerName(x.worker)} · ${XO_SPLIT[x.split]}${x.d === x.worker ? " (self-design)" : ""}\nselected designs: ${x.reps.map(s => `rep ${s.rep} ${pct(s.test)}`).join(", ")}\nmean ${pct(d3.mean(x.reps, s => s.test))}`);
    });
  });
  foot.textContent = "Mean test score of the two replicates' selected designs; colour is the difference from the one-call control in that column (format-CoT or format-explicit code CoT). Dashed outline: the designer designs for itself. Haiku was not a worker because Copilot withheld its JSON replies; Sonnet did not work on ARC (cost).";
}

function drawQ6(parent) {
  parent.append(el("h3", "Three apparent contradictions"));
  const plain = DATA.copilot.plain, a = DATA.controls.a.contrasts;
  const sonnetSelf = DATA.crossover.searches.filter(s => s.split === "drop" && s.designer === "sonnet" && s.worker === "sonnet");
  const pairs = [
    [["Open DROP · Mistral-7B", `${signed(a["Format-CoT vs CoT"].estimate)} F1`, "format-CoT over CoT; the searched design beats format-CoT by " + signed(a["Selected design vs format-CoT"].estimate)],
      ["Is it just the answer format?", "Worker capability: a weak reader needs more than format"],
      ["Copilot stock DROP", `+${fmt(d3.min(plain, r => r.gain.estimate))} to +${fmt(d3.max(plain, r => r.gain.estimate))} F1`, `format-CoT over CoT; on DROP-hard Sonnet's own designs beat format-CoT by ${sonnetSelf.map(s => signed(s.vsControl.estimate)).join(", ")}`]],
    [["Open ARC · gpt-oss-120b for Phi-4", "7 / 60", "test tasks solved by the designer's own program, with no worker call"],
      ["Does the design work without the worker?", "Worker strength: an 11% worker invites the designer to solve the task itself"],
      ["Copilot ARC-hard v2 · six selections", `0 / ${DATA.crossover.attribution[0].runs}`, "task runs scored with the worker disabled, for every selected design"]],
    [["vLLM on Snellius", "Context & caps", "65k context overflows, a 4k JSON cap that truncated reasoning workers"],
      ["What breaks in operation?", "Platform, not science: both need controls"],
      ["Copilot SDK", "Hosted behaviour", "Opus rejects worker prompts, Haiku's JSON replies withheld, Sonnet's hidden billed pre-call, ignored max_tokens"]],
  ];
  const host = el("div");
  pairs.forEach(([l, m, r]) => {
    const row = el("div", null, "versus");
    const side = ([title, big, detail]) => { const s = el("div", null, "side"); s.append(document.createTextNode(title), el("b", big), document.createTextNode(detail)); return s; };
    const mid = el("div", null, "mid");
    mid.append(el("strong", m[0]), document.createTextNode(m[1]));
    row.append(side(l), mid, side(r));
    host.append(row);
  });
  parent.append(host);
  const foot = el("p", "Open-model numbers from the batch-15 controls and the ARC panel; Copilot numbers from Phase 3.2 and the crossover attribution cell.", "footnote");
  parent.append(foot);
  sourceButton(parent, "workerFree", "Open-model worker-free check");
  parent.append(document.createTextNode(" "));
  sourceButton(parent, "xover.attribution", "ARC-hard attribution");
}

function drawQ7(parent) {
  const {div, foot} = qChartHost(parent, "q7-chart", "Best one-call agent against the ceiling", "");
  const pts = [];
  const short = {"claude-haiku-5.5": "Haiku", "gpt-6-luna": "Luna", "gpt-5.6-luna": "GPT-5.6 Luna", "claude-sonnet-5.5": "Sonnet", "gpt-6.1-sol": "GPT-6.1 Sol"};
  DATA.copilot.screen.filter(r => !/^DROP/.test(r.domain)).forEach(r => pts.push({row: r.domain === "GPQA" ? "GPQA Diamond" : r.domain, v: r.cot, who: short[r.worker] || r.worker, kind: "copilot", agent: "CoT"}));
  DATA.copilot.plain.forEach(r => pts.push({row: "DROP (stock)", v: r.format, who: short[r.worker] || r.worker, kind: "copilot", agent: "format-CoT"}));
  pts.push({row: "DROP (stock)", v: DATA.copilot.luna.formatRuns[0].format, who: "Luna", kind: "copilot", agent: "format-CoT"});
  DATA.copilot.arc.considered.forEach(r => pts.push({row: "ARC (stock)", v: 100 * r.best_one_call, who: short[r.worker] || r.worker, kind: "copilot", agent: "best one-call agent"}));
  const nativeCot = DATA.controls.b.rows.find(r => r.agent === COT);
  pts.push({row: "MGSM", v: nativeCot.testNative, who: "Qwen3-30B-A3B (native)", kind: "open", agent: "CoT"});
  DATA.reported.arcNative.rows.filter(r => !/Phi-4/.test(r.worker)).forEach(r => pts.push({row: "ARC (stock)", v: r.cot, who: `${r.worker} (native)`, kind: "open", agent: "CoT, 20 validation tasks"}));
  DATA.reported.workers.rows.filter(r => r.mmluCot != null && !/Mistral|Phi/.test(r.worker)).forEach(r => pts.push({row: "MMLU", v: r.mmluCot, who: r.worker, kind: "open", agent: "CoT"}));
  Object.entries(DATA.crossover.references.drop).forEach(([w, ref]) => { const a = ref.agents.find(x => /minimal answer format/.test(x.name)); pts.push({row: "DROP-hard", v: a.run, who: XO_SHORT[w], kind: "hard", agent: "format-CoT"}); });
  const arcCtl = DATA.crossover.references.arc.luna.agents.find(a => a.name === "Format-Explicit Code CoT");
  pts.push({row: "ARC-hard v2", v: arcCtl.run, who: "Luna", kind: "hard", agent: "format-explicit code CoT"});
  const rows = ["MGSM", "MMLU", "GPQA Diamond", "DROP (stock)", "ARC (stock)", "DROP-hard", "ARC-hard v2"];
  const rowH = 30;
  const {svg, width} = chart(div, 20 + rows.length * rowH + 40, 380);
  const x = d3.scaleLinear().domain([50, 100]).range([120, width - 16]);
  const bottom = 16 + rows.length * rowH;
  svg.append("rect").attr("x", x(85)).attr("width", x(100) - x(85)).attr("y", 6).attr("height", bottom - 6).attr("fill", "var(--cp-danger)").attr("opacity", .1);
  text(svg, x(92.5), bottom + 30, "≥ 85%: saturated by the crossover's rule", "muted-label", "middle");
  xGrid(svg, x, bottom, 6, 5);
  rows.forEach((row, i) => {
    const yy = 20 + i * rowH;
    if (row === "DROP-hard") svg.append("line").attr("x1", 0).attr("x2", width).attr("y1", yy - 15).attr("y2", yy - 15).attr("stroke", "var(--cp-border)");
    text(svg, 112, yy + 4, row, "chart-label", "end").style("font-weight", row.includes("hard") ? "600" : null);
    const mine = pts.filter(p => p.row === row);
    const g = svg.append("g").selectAll("path").data(mine).join("path")
      .attr("transform", (p, k) => `translate(${x(Math.max(50, p.v))},${yy + (k % 2 ? 4 : -4)})`)
      .attr("d", p => d3.symbol().type(p.kind === "open" ? d3.symbolSquare : p.kind === "hard" ? d3.symbolDiamond : d3.symbolCircle).size(p.kind === "hard" ? 110 : 60)())
      .attr("fill", p => p.kind === "open" ? "var(--cp-surface)" : p.kind === "hard" ? "var(--cp-accent)" : "var(--cp-link)")
      .attr("stroke", p => p.kind === "open" ? "var(--cp-text-muted)" : "var(--cp-surface)").attr("stroke-width", 1.4);
    interactive(g, p => `${p.row} · ${p.who}\n${p.agent}: ${pct(p.v)}${p.v < 50 ? " (off scale)" : ""}`);
  });
  bottomAxis(svg, x, bottom, 5, d => `${d}%`);
  qLegend(parent, [["Copilot worker (validation screen; stock DROP: format-CoT on test)", "var(--cp-link)"], ["Open model on vLLM (CoT)", "var(--cp-surface)", "square"], ["Crossover hard split (test)", "var(--cp-accent)", "square"]]);
  parent.querySelector(".legend span:nth-child(2) i").style.border = "1.5px solid var(--cp-text-muted)";
  foot.textContent = "Every classic domain has a one-call agent at or above 85% for at least one modern model; the hard splits sit at 68–77%. Hover a mark for the model.";
}
