// ---- 01 Overview --------------------------------------------------------------------
const PANEL_GROUP = {
  mmlu: "MMLU · Mistral-7B worker", mgsm: "MGSM · Qwen3-30B-A3B worker",
  drop: "DROP · Mistral-7B worker", arc: "ARC · Phi-4 worker",
};
function strongestName(exp) { return DATA.panels[exp].strongest; }
function overviewRows(mode) {
  const rows = [];
  VLLM.forEach(exp => {
    const panel = DATA.panels[exp];
    const ref = mode === "sc" ? SC : panel.strongest;
    const pooled = panel.pooled ? "pooled" : "same cell";
    [...panel.cells].sort(byDesigner).forEach(cell => {
      const value = cell.references[ref];
      rows.push({
        group: PANEL_GROUP[exp], groupNote: `vs ${SHORT_REF[ref]} (${pooled})`,
        label: designerShort(cell.designer) + (exp === "mgsm" && cell.designer === "qwen30" ? " (self)" : ""),
        sub: `${cell.selectedName} · generation ${cell.selectedGeneration} · test ${pct(cell.test)}`,
        value, note: cell.test == null ? "Test pending" : null,
        onClick: () => openDesign(cell.selected),
      });
    });
  });
  const key = mode === "sc" ? "vsSC" : "vsFormat";
  const refLabel = mode === "sc" ? "Self-Consistency" : "format-CoT";
  const cp = DATA.copilot;
  cp.phase2.forEach(r => rows.push({group: "Copilot DROP · Claude Haiku 5.5 worker", groupNote: `vs ${refLabel} (same cell)`,
    label: `Haiku self · rep ${r.rep}`, sub: r.selected, value: r[key], onClick: () => openCopilot(`cp2_claude-haiku-5.5_drop_claude-haiku-5.5_${r.rep}`)}));
  cp.effortSearch.filter(r => r.effort !== "Default (Phase 2 a, b)").forEach(r => rows.push({group: "Copilot DROP · Claude Haiku 5.5 worker",
    label: `Haiku self · effort ${r.effort.toLowerCase()}`, sub: r.selected, value: r[key],
    onClick: () => openCopilot(`cp3_effort_drop_claude-haiku-5.5_${r.effort.toLowerCase()}`)}));
  const random = cp.random.find(r => r.run.startsWith("Random"));
  rows.push({group: "Copilot DROP · Claude Haiku 5.5 worker", label: "Random recombination", style: "control",
    sub: "No designer: seeds spliced at random", value: random[key], onClick: () => openCopilot("cp3_random_drop_claude-haiku-5.5")});
  const luna = cp.luna;
  luna.searches.forEach(r => {
    const who = r.designer === "gpt-6-luna" ? "Luna self" : "Haiku→Luna";
    const mode_ = r.mode === "seq" ? "seq" : "batch-3";
    const cell = `cpl_${r.mode}_${r.designer}_drop_gpt-6-luna_${r.rep}`;
    rows.push({group: "Copilot DROP · GPT-6 Luna worker", groupNote: `vs ${refLabel} (same cell)`, label: `${who} · ${mode_} ${r.rep}`,
      sub: r.selected, value: r[key], onClick: () => openCopilot(cell)});
  });
  luna.effortSearch.forEach(r => rows.push({group: "Copilot DROP · GPT-6 Luna worker", label: `Luna self · effort ${r.effort}`,
    sub: r.selected, value: r[key], onClick: () => openCopilot(`cpl_effort_gpt-6-luna_drop_gpt-6-luna_${r.effort}`)}));
  rows.push({group: "Copilot DROP · GPT-6 Luna worker", label: "Random recombination", style: "control",
    sub: "No designer", value: luna.random[key], onClick: () => openCopilot("cpl_random_drop_gpt-6-luna")});
  // Crossover: the strongest control is format-CoT on DROP-hard and the best seed on ARC-hard v2.
  [["drop", "luna", "DROP-hard · GPT-6 Luna worker", "vsControl", "format-CoT"], ["drop", "sonnet", "DROP-hard · Claude Sonnet 5.5 worker", "vsControl", "format-CoT"],
    ["arc", "luna", "ARC-hard v2 · GPT-6 Luna worker", "vsBestSeed", "best seed"]].forEach(([split, worker, group, strongKey, strongLabel]) => {
    const k = mode === "sc" ? "vsSC" : strongKey;
    ["sonnet", "haiku", "luna"].forEach(d => ["a", "b"].forEach(r => {
      const x = DATA.crossover.searches.find(s => s.split === split && s.designer === d && s.worker === worker && s.rep === r);
      if (!x) return;
      rows.push({group: `Crossover ${group}`, groupNote: `vs ${mode === "sc" ? "Self-Consistency" : strongLabel} (same split)`,
        label: `${designerShort(d).replace(" 5.5", "")} ${d === worker ? "self" : "→ " + designerShort(worker).replace(" 5.5", "")} · ${r}`,
        sub: `${x.selectedName} · test ${pct(x.test)}`, value: x[k], onClick: () => openCopilot(x.cell)});
    }));
    if (worker === "luna") {
      const random = DATA.crossover.random[split];
      rows.push({group: `Crossover ${group}`, label: "Random recombination", style: "control", sub: "No designer", value: random[k], onClick: () => openCopilot(random.cell)});
    }
  });
  return rows;
}
function renderOverviewForest() {
  const rows = overviewRows(state.overviewRef);
  forest("#overview-forest", rows, {domain: [-30, 30], left: 150, right: 140, rowHeight: 22, minWidth: 560,
    axisLabel: "Selected design minus reference on test (points; DROP in F1)"});
  const designers = rows.filter(r => r.style !== "control" && r.value);
  const nAbove = designers.filter(r => above(r.value)).length, nBelow = designers.filter(r => below(r.value)).length;
  const where = d3.rollups(designers.filter(r => above(r.value)), v => v.length, r => r.group).map(([g, n]) => `${g.replace(/ worker$/, "")} ${n}`).join("; ");
  $("#overview-forest-note").textContent = `${designers.length} searches with a test score. ` +
    (state.overviewRef === "sc"
      ? `Against Self-Consistency, ${nAbove} intervals lie above zero and ${nBelow} below — the classic ADAS reading.`
      : `Against the strongest control, ${nAbove} lie above zero (${where}) and ${nBelow} below.`) +
    " Nemotron-Nano's MGSM selection (−46.9 vs Debate, −42.1 vs SC) is off scale. Crossover splits are harder by construction; compare within a group. Click a row to open the design.";
}
function renderOverviewMetrics() {
  const counts = DATA.meta.counts;
  const vllm = VLLM.reduce((s, k) => s + counts[k].generated, 0);
  const copilot = counts["copilot-haiku"].generated + counts["copilot-luna"].generated;
  const xover = ["xover-drop-luna", "xover-drop-sonnet", "xover-arc-luna"].reduce((n, k) => n + (counts[k]?.generated || 0), 0);
  const strong = overviewRows("strongest").filter(r => r.style !== "control" && r.value);
  const weak = overviewRows("sc").filter(r => r.style !== "control" && r.value);
  const b = DATA.controls.b.rows.find(r => r.agent === COT);
  const metrics = [
    ["Designs written and drawn", d3.format(",")(vllm + copilot + xover), `${vllm} open models · ${copilot} Copilot · ${xover} crossover · ${d3.format(",")(DATA.meta.diagrams)} distinct diagrams incl. GPT-3.5`],
    ["Searches beating the strongest control", `${strong.filter(r => above(r.value)).length} / ${strong.length}`, d3.rollups(strong.filter(r => above(r.value)), v => v.length, r => r.group.replace(/^Crossover /, "").replace(/ worker$/, "")).map(([g, n]) => `${g} ${n}`).join(" · "), "accent"],
    ["…beating Self-Consistency instead", `${weak.filter(r => above(r.value)).length} / ${weak.length}`, "The classic baseline flatters the search"],
    ["Worker vs designer effect", `${signed(DATA.crossover.effects.worker.estimate)} vs ${signed(DATA.crossover.effects.designer.estimate)}`, "DROP-hard 2 × 2 crossover, F1 points: upgrade the worker first"],
  ];
  const host = clear($("#overview-metrics"));
  metrics.forEach(([label, value, detail, cls]) => {
    const card = el("article", null, "metric");
    card.append(el("div", label, "label"), el("div", value, `value${cls ? " " + cls : ""}`), el("div", detail, "detail"));
    host.append(card);
  });
}
function renderOverviewFindings() {
  const arc = Object.fromEntries(DATA.panels.arc.cells.map(c => [c.designer, c]));
  const drop = Object.fromEntries(DATA.panels.drop.cells.map(c => [c.designer, c]));
  const a = DATA.controls.a.contrasts;
  const b = DATA.controls.b.rows.find(r => r.agent === COT);
  const mmlu = DATA.panels.mmlu.cells.map(c => c.references[SC].estimate);
  const xs = DATA.crossover.searches, xe = DATA.crossover.effects;
  const sonnetSelf = xs.filter(x => x.split === "drop" && x.designer === "sonnet" && x.worker === "sonnet");
  const fcSonnet = DATA.crossover.references.drop.sonnet.agents.find(a => /minimal answer format/.test(a.name));
  const lunaBest = d3.max(xs.filter(x => x.split === "drop" && x.worker === "luna"), x => x.test);
  const arcSearches = xs.filter(x => x.split === "arc");
  const findings = [
    ["01 · ARC REPRODUCES", `+${fmt(arc.qwen35.references[QD].estimate)}`, "good", "With a weak, non-reasoning worker, the search beats every seed.",
      `Phi-4 on ARC: selected designs 30–36% on test against 17–21% for the five hand-designed agents. Qwen3.5-35B-A3B's “${arc.qwen35.selectedName}” beats the best pooled seed by ${interval(arc.qwen35.references[QD])}; Qwen3.5-27B by ${interval(arc.qwen27.references[QD])}. ADAS reported 8.0% → 13.7% with GPT-3.5.`, "arcPanel"],
    ["02 · A DESIGNER SOLVES ARC", "7 / 60", "", "Part of one ARC gain is the designer's own program.",
      "gpt-oss-120b wrote a hand-coded search over rotations, flips, colour maps and crops. It answers 7 of 60 test tasks correctly with no worker call; on the rest the worker fallback scores like the seeds.", "dslSolver"],
    ["03 · MMLU: NO GAIN", `${signed(d3.min(mmlu))} to ${signed(d3.max(mmlu))}`, "", "Selected designs against Self-Consistency.",
      "All eight intervals include zero. 12 of 240 designs are significantly above CoT-SC on test, about twice chance, but 128 validation questions never pick them.", "mmluPanel"],
    ["04 · MGSM: NOTHING ABOVE DEBATE", "0 / 237", "bad", "Designs significantly better than LLM Debate.",
      "200 are significantly worse. Three searches beat Self-Consistency (+2.2 to +2.9) only by matching Debate at 1.3–12× its tokens. All 293 agents together leave 10 test questions unsolved.", "mgsmPanel"],
    ["05 · DROP: ONE SMALL, REAL GAIN", `+${fmt(drop.qwen27.references[DEBATE].estimate)}`, "good", "Qwen3.5-27B vs pooled Debate, Mistral-7B worker.",
      `${interval(drop.qwen27.references[SC])} against the best seed (CoT-SC). Not answer format: format-CoT gains ${interval(a["Format-CoT vs CoT"])} on Mistral, and the design beats it by ${interval(a["Selected design vs format-CoT"])}. 0 of 90 designs score without the worker.`, "dropPanel"],
    ["06 · COPILOT: IT IS THE FORMAT", "8 / 8 → 0 / 8", "", "Clear the SC bar → beat format-CoT.",
      "Claude Haiku 5.5 found +12.8 to +14.7 over Self-Consistency on DROP. One call of CoT told the answer format matches it. In the GPT-6 Luna replication every search clears +5 over SC; none beats format-CoT and six fall below it.", "copilot.summary"],
    ["07 · NATIVE REASONING CLOSES THE GAP", signed(b.vsJsonDebate.estimate), "", "Native CoT minus JSON-forced Debate, MGSM.",
      `Served with its reasoning parser, Qwen3-30B-A3B's plain CoT scores ${pct(b.testNative)} on test: level with the scaffold the search could not beat. On ARC, native CoT beats every 4k-JSON scaffold by +10 to +26 points.`, "batch15"],
    ["08 · FIELD ORDER BREAKS DESIGNS", "59 / 60", "bad", "MGSM answer-first designs below 50%.",
      "Against 8 of 177 reasoning-first designs. A designer habit: Nemotron-Nano 30/30, gpt-oss-20b 28/30. Harmless on MMLU, fatal where the worker must reason.", "fieldOrder"],
    ["09 · DROP-HARD: SEARCH BEATS FORMAT-COT", sonnetSelf.map(x => signed(x.vsControl.estimate)).join(", "), "good", "Sonnet designing for itself vs one-call format-CoT.",
      `The first clear Copilot win over the one-line control, once the split had headroom (format-CoT ${pct(fcSonnet.run)}). It costs ${sonnetSelf.map(x => x.credits.toFixed(1)).join("–")} credits per question, 5–10× format-CoT. Haiku designing for Sonnet only matched it.`, "xover.drop"],
    ["10 · THE WORKER MATTERS MORE", `${signed(xe.worker.estimate)} vs ${signed(xe.designer.estimate)}`, "", "Worker vs designer effect, DROP-hard 2 × 2.",
      `A stronger designer pays off mainly on the stronger worker (interaction ${interval(xe.interaction)}). GPT-6 Luna's best searched design (${pct(lunaBest)}) stays below one call of Sonnet with format-CoT. Designs carry their designer's fingerprint whoever runs them.`, "xover.effects"],
    ["11 · ARC-HARD: ALGORITHMS, NOT FORMAT", `+${Math.floor(d3.min(arcSearches, x => x.vsControl.estimate))} to +${Math.round(d3.max(arcSearches, x => x.vsControl.estimate))}`, "good", "Every ARC-hard v2 search over one call of the worker.",
      `Designs have GPT-6 Luna write Python programs and score them on the demonstrations; leave-one-out validation arose independently in four searches. All six selections score 0 of 142 without the worker. Only ${arcSearches.filter(x => above(x.vsBestSeed)).length} of 6 beat the best multi-call seed; best design ${pct(d3.max(arcSearches, x => x.test))} (see the dihedral caveat).`, "xover.arc"],
    ["PENDING · STOCK DESIGNER", "Unconfirmed", "", "Blind, stock-format re-run of the best MGSM designer.",
      "Tests the two protocol deviations found in the fidelity audit (informed designer, strict reply schema). Queued on Snellius in batch 15; its completion was still an open item on November 27.", "assess.open"],
  ];
  const host = clear($("#overview-findings"));
  findings.forEach(([eyebrow, number, cls, caption, body, ref]) => {
    const card = el("article", null, "card finding");
    card.append(el("div", eyebrow, "eyebrow"), el("div", number, `num${cls ? " " + cls : ""}`), el("h3", caption));
    const p = el("p", body, "grow");
    card.append(p);
    sourceButton(card, ref, "Evidence");
    host.append(card);
  });
}
function renderTimeline() {
  const events = [
    ["OCT 12–13 · BATCH 1", "Screens choose the setup", "Workers near ceiling except Mistral-7B on MMLU; nine designers can all design."],
    ["OCT 14–15 · BATCHES 5–7", "MMLU panel: a null", "Eight designers, 30 generations each: −1.4 to +1.5 vs Self-Consistency."],
    ["OCT 15–19 · BATCHES 8–10", "MGSM panel: nothing above Debate", "Answer-first field order found; test evaluation completed under per-design caps."],
    ["OCT 20", "Fidelity audit", "Two real deviations from stock ADAS: informed designer and strict schema."],
    ["OCT 21–28 · BATCHES 11–12", "ARC screens", "4k JSON cap truncated reasoning workers; native reasoning beats every scaffold."],
    ["OCT 28–NOV 2 · COPILOT", "Hosted-model arm", "Haiku reproduces ADAS on DROP; format-CoT explains it; GPT-6 Luna replication agrees."],
    ["OCT 29–30 · BATCH 13", "ARC panel with Phi-4", "First clear gain: +9 to +15 over the best seed."],
    ["NOV 1–2 · BATCH 14", "DROP panel with Mistral-7B", "One designer gains +5.6 over Debate; small against CoT-SC."],
    ["NOV 9–11 · BATCH 15", "Reviewer controls", "DROP gain is not format nor worker-free; native MGSM CoT equals Debate. Stock designer queued."],
    ["NOV 23–26 · CROSSOVER", "Designer × worker on hard splits", "DROP-hard and ARC-hard v2 built to have headroom; 16 searches in 66 hours. Worker effect 2.5× the designer's; first win over format-CoT."],
    ["NOV 27", "Merged; seven-question synthesis", "Crossover merged into main; the study assessment answers seven questions across both arms."],
  ];
  const host = clear($("#overview-timeline"));
  events.forEach(([date, title, body]) => {
    const item = el("article");
    item.append(el("div", date, "date"), el("h3", title), el("p", body));
    host.append(item);
  });
}
function renderOverview() {
  renderOverviewMetrics();
  segmented("#overview-reference", "ref", state.overviewRef, value => { state.overviewRef = value; renderOverviewForest(); });
  renderOverviewForest();
  renderOverviewFindings();
  renderTimeline();
}
function renderChrome() {
  const pills = clear($("#hero-pills"));
  ["New: designer × worker crossover", "New: seven-question synthesis", "MMLU · MGSM · DROP · ARC panels", "Copilot arm: Haiku + GPT-6 Luna", "Design space, 7 embeddings", "Original GPT-3.5 archives"]
    .forEach(label => pills.append(el("span", label, "pill")));
  const counts = DATA.meta.counts;
  const total = [...VLLM, "copilot-haiku", "copilot-luna", "xover-drop-luna", "xover-drop-sonnet", "xover-arc-luna"].reduce((s, k) => s + (counts[k]?.generated || 0), 0);
  $("#footer-counts").textContent = `${d3.format(",")(total)} generated designs · 22 open-model searches · 16 Copilot cells · 16 crossover searches · 164 original agents`;
  $("#footer-dates").textContent = `Findings through ${DATA.meta.findingsThrough}; run log through ${DATA.meta.runlogThrough}; data commit ${DATA.meta.dataCommit}`;
  $("#top-status").lastChild.textContent = `Local evidence · ${DATA.meta.runlogThrough}`;
}
