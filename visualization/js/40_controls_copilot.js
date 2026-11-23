// ---- 04 Controls --------------------------------------------------------------------
function renderControls() {
  const a = DATA.controls.a, b = DATA.controls.b;
  const pooledFrom = name => Number((Object.keys(a.contrasts).find(k => k.includes(name)) || "").match(/\(([\d.]+)%\)/)?.[1]);
  const pooledSC = pooledFrom("Self-Consistency") || DATA.panels.drop.pooledSeedTest[SC];
  const pooledDebate = pooledFrom("LLM Debate") || DATA.panels.drop.pooledSeedTest[DEBATE];
  // A: three agents on the same 800 questions, with pooled references.
  {
    const {svg, width} = chart("#ctl-a-chart", 150, 420);
    const x = d3.scaleLinear().domain([30, 50]).range([180, width - 20]);
    xGrid(svg, x, 118, 10, 5);
    [[pooledSC, "CoT-SC pooled", 1], [pooledDebate, "Debate pooled", -1]].forEach(([value, label, side]) => {
      svg.append("line").attr("x1", x(value)).attr("x2", x(value)).attr("y1", 18).attr("y2", 118).attr("stroke", "var(--cp-text-muted)").attr("stroke-dasharray", "3 4");
      text(svg, x(value) + side * 4, 14, `${label} ${fmt(value)}`, "muted-label", side > 0 ? "start" : "end");
    });
    const agents = a.agents.map((r, i) => ({...r, short: i === 0 ? "CoT (seed, re-run)" : i === 1 ? "Format-CoT" : "Qwen3.5-27B selection"}));
    agents.forEach((r, i) => {
      const yy = 44 + i * 26;
      const g = svg.append("g").datum(r);
      text(g, 170, yy + 4, r.short, "chart-label", "end");
      g.append("line").attr("x1", x(30)).attr("x2", x(r.f1)).attr("y1", yy).attr("y2", yy).attr("stroke", "var(--cp-border)");
      g.append("circle").attr("cx", x(r.f1)).attr("cy", yy).attr("r", 6).attr("fill", i === 2 ? "var(--cp-accent)" : "var(--cp-surface)").attr("stroke", i === 2 ? "var(--cp-accent)" : "var(--cp-text-muted)").attr("stroke-width", 1.6);
      text(g, x(r.f1) + 10, yy + 4, `${fmt(r.f1)} F1`, "muted-label");
      interactive(g, d => `${d.agent}\nTest F1 ${fmt(d.f1)} · ${d.zero} of 800 questions at F1 0`);
    });
    bottomAxis(svg, x, 118, 5);
    text(svg, (180 + width - 20) / 2, 146, "Test F1 on the same 800 questions", "muted-label", "middle");
  }
  const contrastRows = Object.entries(a.contrasts).map(([label, value]) => ({
    label: label.replace("Self-Consistency with Chain-of-Thought", "CoT-SC").replace("LLM Debate", "Debate").replace(/ pooled over the 3 panel cells \([\d.]+%\)/, " (pooled)").replace("Selected design", "Selection"),
    value, sub: label,
  }));
  forest("#ctl-a-forest", contrastRows, {domain: [-8, 12], left: 190, right: 130, rowHeight: 26, axisLabel: "Paired difference (F1 points)"});
  $("#ctl-a-note").textContent = `Re-running the selected design moved it from ${fmt(a.rerun[0])} to ${fmt(a.rerun[1])} F1; CoT across four runs on these questions: ${a.cotRuns.map(fmt).join(", ")}. Format-CoT gives more empty answers (F1 0 on ${a.agents[1].zero} questions vs ${a.agents[0].zero} for CoT).`;
  // A2: worker-free table.
  makeTable("#ctl-wf-chart", ["Cell", "Seeds scoring", "Designs scoring", "Stub calls", "Minutes"],
    a.workerFree.map((r, i) => [designerName(r.cell.replace("pdr_", "").replace("_a", "").replace("gpt-oss-120b", "oss120").replace("qwen3.5-27b", "qwen27").replace("qwen3.5-35b-a3b", "qwen35")),
      r.seeds.join(" / "), r.designs.join(" / "), d3.format(",")(a.workerFreeRuns[i].stubCalls), a.workerFreeRuns[i].minutes]));
  const dsl = DATA.motifs.find(m => m.experiment === "arc" && m.designer === "oss120");
  $("#ctl-dsl-count").textContent = dsl ? `${Math.round(dsl.directTask * dsl.n)}` : "–";
  // B: native vs JSON per seed agent.
  {
    const rows = b.rows;
    const {svg, width} = chart("#ctl-b-chart", 40 + rows.length * 30 + 40, 460);
    const x = d3.scaleLinear().domain([76, 94]).range([170, width - 70]);
    const debate = rows.find(r => r.agent === DEBATE).testJson;
    xGrid(svg, x, 40 + rows.length * 30, 18, 5);
    svg.append("line").attr("x1", x(debate)).attr("x2", x(debate)).attr("y1", 14).attr("y2", 40 + rows.length * 30).attr("stroke", "var(--cp-text-muted)").attr("stroke-dasharray", "2 3");
    text(svg, x(debate), 10, `JSON Debate ${fmt(debate)}`, "muted-label", "middle");
    rows.forEach((r, i) => {
      const yy = 34 + i * 30;
      const g = svg.append("g").datum(r);
      text(g, 160, yy + 4, SHORT_REF[r.agent] || r.agent.replace("Dynamic Assignment of Roles", "Dynamic roles").replace("Step-back Abstraction", "Step-back"), "chart-label", "end");
      g.append("line").attr("x1", x(r.testJson)).attr("x2", x(r.testNative)).attr("y1", yy).attr("y2", yy).attr("stroke", "var(--cp-accent)").attr("stroke-width", 2);
      g.append("circle").attr("cx", x(r.testJson)).attr("cy", yy).attr("r", 5).attr("fill", "var(--cp-surface)").attr("stroke", "var(--cp-text-muted)").attr("stroke-width", 1.5);
      g.append("circle").attr("cx", x(r.testNative)).attr("cy", yy).attr("r", 5).attr("fill", "var(--cp-accent)");
      text(g, width - 4, yy + 4, `${signed(r.nativeVsJson.estimate)}`, "muted-label", "end");
      interactive(g, d => `${d.agent}\nJSON-forced (pooled) ${pct(d.testJson)} → native ${pct(d.testNative)}\nNative vs JSON ${interval(d.nativeVsJson)}\nvs JSON Debate ${interval(d.vsJsonDebate)}\n${d.calls} calls · ${d3.format(",")(d.tokens)} completion tokens per question`);
    });
    bottomAxis(svg, x, 40 + rows.length * 30, 5);
  }
  const cot = b.rows.find(r => r.agent === COT);
  $("#ctl-b-note").textContent = `Validation CoT baseline (128 × 5): JSON-forced ${pct(b.cotBaseline.json)} → native ${pct(b.cotBaseline.native)}. On test, native CoT vs JSON Debate ${interval(cot.vsJsonDebate)}; native Debate vs native CoT ${interval(b.contrasts["Native Debate vs native CoT"])}. Native CoT uses 1 call and ~${d3.format(",")(cot.tokens)} completion tokens per question; JSON Debate used 7 calls.`;
  if (!DATA.controls.c.pending) { $("#ctl-c-tag").textContent = "Reported"; $("#ctl-c-status").textContent = "Results available — see controls_report.md"; }
  // Format gain across workers.
  const plain = Object.fromEntries(DATA.copilot.plain.map(r => [r.worker, r]));
  const transfer = Object.fromEntries(DATA.copilot.transfer.map(r => [r.worker, r]));
  const lunaRef = DATA.copilot.luna.formatRuns[0];
  const formatRows = [
    {label: "Mistral-7B (vLLM)", value: a.contrasts["Format-CoT vs CoT"], sub: "Control A, 800 questions"},
    {label: "Claude Haiku 5.5", value: plain["claude-haiku-5.5"].gain, sub: "Phase 3.2"},
    {label: "GPT-6.1 Sol", value: plain["gpt-6.1-sol"].gain, sub: "Phase 3.2"},
    {label: "Claude Sonnet 5.5", value: plain["claude-sonnet-5.5"].gain, sub: "Phase 3.2"},
    {label: "GPT-6 Luna", value: {estimate: +(lunaRef.format - lunaRef.cot).toFixed(1), low: +(lunaRef.format - lunaRef.cot).toFixed(1), high: +(lunaRef.format - lunaRef.cot).toFixed(1)}, sub: `Luna replication: CoT ${pct(lunaRef.cot)} → format-CoT ${pct(lunaRef.format)}`},
    {label: "GPT-5.6 Luna", value: {estimate: +(transfer["gpt-5.6-luna"].format - transfer["gpt-5.6-luna"].cot).toFixed(1), low: +(transfer["gpt-5.6-luna"].format - transfer["gpt-5.6-luna"].cot).toFixed(1), high: +(transfer["gpt-5.6-luna"].format - transfer["gpt-5.6-luna"].cot).toFixed(1)}, sub: "Phase 3.4 cell"},
  ];
  forest("#ctl-format-chart", formatRows, {domain: [-5, 30], left: 160, right: 150, rowHeight: 28, leftLabel: "Format hurts", rightLabel: "Format helps", axisLabel: "Format-CoT minus CoT on DROP (F1 points)"});
}

// ---- 05 Copilot arm ----------------------------------------------------------------------
function renderCopilot() {
  const cp = DATA.copilot, luna = cp.luna;
  const total = cp.spend.find(r => r.item === "Total").credits;
  $("#copilot-credits").textContent = `${d3.format(",")(total)} (Phases 0–3) + ${d3.format(",")(Math.round(luna.credits))} (Luna replication)`;
  const metrics = [
    ["Haiku self-design vs Self-Consistency", cp.phase2.map(r => signed(r.vsSC.estimate)).join(" / "), "Two replicates, 300 test questions"],
    ["…vs format-CoT (one call)", cp.phase2.map(r => signed(r.vsFormat.estimate)).join(" / "), "Both intervals include zero", "accent"],
    ["Luna replication: ≥ +5 over SC", `${luna.searches.filter(r => r.vsSC.estimate >= 5).length} / ${luna.searches.length}`, "Pre-registered headline criterion"],
    ["…significantly below format-CoT", `${luna.searches.filter(r => below(r.vsFormat)).length} / ${luna.searches.length}`, "None above it"],
  ];
  const host = clear($("#copilot-metrics"));
  metrics.forEach(([label, value, detail, cls]) => {
    const card = el("article", null, "metric");
    card.append(el("div", label, "label"), el("div", value, `value${cls ? " " + cls : ""}`), el("div", detail, "detail"));
    host.append(card);
  });
  // Accuracy-cost front.
  {
    const points = [];
    cp.plain.forEach(r => {
      const name = {"claude-haiku-5.5": "Haiku 5.5", "gpt-6.1-sol": "GPT-6.1 Sol", "claude-sonnet-5.5": "Sonnet 5.5"}[r.worker] || r.worker;
      points.push({label: `${name} CoT`, f1: r.cot, credits: r.credits, kind: "cot"});
      points.push({label: `${name} format-CoT`, f1: r.format, credits: r.credits, kind: "format"});
    });
    cp.phase2.forEach(r => points.push({label: `Searched design ${r.rep}`, f1: r.test, credits: r.credits, kind: "design"}));
    cp.effortSearch.filter(r => !r.effort.startsWith("Default")).forEach(r => points.push({label: `Search, effort ${r.effort.toLowerCase()}`, f1: r.test, credits: r.credits, kind: "design"}));
    const {svg, width, height} = chart("#copilot-front", 300, 380);
    const x = d3.scaleLog().domain([0.015, 0.7]).range([44, width - 16]);
    const y = d3.scaleLinear().domain([80, 98]).range([height - 34, 10]);
    yGrid(svg, y, 44, width - 16, 5);
    leftAxis(svg, y, 44, 5);
    svg.append("g").attr("class", "axis").attr("transform", `translate(0,${height - 34})`).call(d3.axisBottom(x).tickValues([0.02, 0.05, 0.1, 0.2, 0.5]).tickFormat(d3.format("~g")).tickSize(4).tickPadding(7));
    text(svg, (44 + width - 16) / 2, height - 3, "AI credits per question (log)", "muted-label", "middle");
    const offsets = {"Haiku 5.5 CoT": [8, 4], "Haiku 5.5 format-CoT": [8, -7], "GPT-6.1 Sol CoT": [8, 4], "GPT-6.1 Sol format-CoT": [-8, -8], "Sonnet 5.5 CoT": [-8, 4], "Sonnet 5.5 format-CoT": [-8, -8], "Searched design a": [8, -7], "Searched design b": [-8, 15], "Search, effort low": [8, 4], "Search, effort high": [-8, 15]};
    points.forEach(p => {
      const g = svg.append("g").datum(p);
      g.append("circle").attr("cx", x(p.credits)).attr("cy", y(p.f1)).attr("r", p.kind === "design" ? 6 : 5)
        .attr("fill", p.kind === "format" ? "var(--cp-accent)" : "var(--cp-surface)")
        .attr("stroke", p.kind === "design" ? "var(--cp-text)" : p.kind === "format" ? "var(--cp-accent)" : "var(--cp-text-muted)").attr("stroke-width", p.kind === "design" ? 2 : 1.5);
      const [dx, dy] = offsets[p.label] || [8, 4];
      text(g, x(p.credits) + dx, y(p.f1) + dy, `${p.label} ${fmt(p.f1)}`, "muted-label", dx < 0 ? "end" : "start");
      interactive(g, d => `${d.label}\nTest F1 ${fmt(d.f1)} · ${d.credits} credits per question`);
    });
  }
  // Random recombination vs designers.
  {
    const rows = [];
    cp.random.forEach(r => {
      const label = r.run.startsWith("Random") ? "Haiku worker · random" : `Haiku worker · ${r.run.replace("Designer, replicate", "designer rep")}`;
      rows.push({group: "vs Self-Consistency", label, value: r.vsSC, style: r.run.startsWith("Random") ? "control" : null});
    });
    rows.push({group: "vs Self-Consistency", label: "Luna worker · random", value: luna.random.vsSC, style: "control"});
    cp.random.forEach(r => {
      const label = r.run.startsWith("Random") ? "Haiku worker · random" : `Haiku worker · ${r.run.replace("Designer, replicate", "designer rep")}`;
      rows.push({group: "vs format-CoT", label, value: r.vsFormat, style: r.run.startsWith("Random") ? "control" : null});
    });
    rows.push({group: "vs format-CoT", label: "Luna worker · random", value: luna.random.vsFormat, style: "control"});
    forest("#copilot-random", rows, {domain: [-28, 20], left: 170, right: 130, rowHeight: 24});
  }
  // Luna forest with toggle.
  segmented("#luna-ref", "ref", state.lunaRef, value => { state.lunaRef = value; renderLunaForest(); });
  renderLunaForest();
  const spread = d3.extent(luna.formatRuns, r => r.format);
  $("#luna-spread").textContent = fmt(spread[1] - spread[0]);
  // Designer comparison chart.
  {
    const rows = luna.searches.map(r => ({...r, who: r.designer === "gpt-6-luna" ? "GPT-6 Luna designs" : "Claude Haiku designs"}));
    const {svg, width} = chart("#luna-designers", 186, 380);
    const x = d3.scaleLinear().domain([68, 98]).range([150, width - 20]);
    xGrid(svg, x, 140, 10, 6);
    const format = d3.mean(luna.formatRuns.slice(0, 2), r => r.format), cot = d3.mean(luna.formatRuns.slice(0, 2), r => r.cot);
    [[format, "format-CoT"], [cot, "CoT"]].forEach(([value, label]) => {
      if (value < 68) return;
      svg.append("line").attr("x1", x(value)).attr("x2", x(value)).attr("y1", 10).attr("y2", 140).attr("stroke", "var(--cp-text-muted)").attr("stroke-dasharray", "3 4");
      text(svg, x(value), 8, `${label} ${fmt(value)}`, "muted-label", "middle");
    });
    const lanes = [["GPT-6 Luna designs", "seq"], ["GPT-6 Luna designs", "batch3"], ["Claude Haiku designs", "seq"], ["Claude Haiku designs", "batch3"]];
    lanes.forEach(([who, mode], i) => {
      const yy = 30 + i * 28;
      text(svg, 140, yy + 4, `${who.replace(" designs", "")} · ${mode === "seq" ? "sequential" : "batch-3"}`, "chart-label", "end");
      rows.filter(r => r.who === who && r.mode === mode).forEach(r => {
        const g = svg.append("g").datum(r);
        g.append("circle").attr("cx", x(r.test)).attr("cy", yy).attr("r", 6).attr("fill", who.startsWith("Claude") ? "var(--cp-accent)" : "var(--cp-border-strong)").attr("stroke", "var(--cp-surface)").attr("stroke-width", 1.5);
        text(g, x(r.test), yy - 9, r.rep, "muted-label", "middle");
        interactive(g, d => `${d.who} · ${d.mode} · rep ${d.rep}\n${d.selected}\nTest ${pct(d.test)} · vs format-CoT ${interval(d.vsFormat)}`);
      });
    });
    bottomAxis(svg, x, 140, 6);
    text(svg, (150 + width - 20) / 2, 180, "Selected design, test F1 (GPT-6 Luna worker)", "muted-label", "middle");
  }
  makeTable("#luna-batch", ["Designer", "Mode", "Rep", "Best val", "Median val", "Test", "Search h"],
    luna.batchVsSeq.map(r => [r.designer, r.mode, r.rep, pct(r.bestVal), pct(r.medianVal), pct(r.test), fmt(r.hours)]));
  // Effort contrasts.
  {
    const rows = [
      ...cp.effortContrast.map(r => ({group: "Claude Haiku 5.5 worker", label: r.agent.replace("Replicate a's design (6 calls)", "Searched design a"), value: r.diff})),
      ...luna.effortContrast.map(r => ({group: "GPT-6 Luna worker", label: r.agent.replace("Self-design a's selection", "Searched design a"), value: r.diff})),
    ];
    forest("#copilot-effort", rows, {domain: [-6, 8], left: 160, right: 130, rowHeight: 24, leftLabel: "High effort worse", rightLabel: "High effort better", axisLabel: "High minus low reasoning effort (F1 points)"});
  }
  {
    const rows = [
      ...cp.transfer.filter(r => !r.worker.includes("source")).map(r => ({group: "Haiku's design (Token-F1 MBR) moved to…", label: r.worker, value: r.vsFormat, sub: `Design ${pct(r.design)} · format-CoT ${pct(r.format)} · vs SC ${interval(r.vsSC)}`})),
      ...luna.transfer.map(r => ({group: "Luna's design (Answer-Type Contract) moved to…", label: r.worker, value: r.vsFormat, sub: `Design ${pct(r.design)} · format-CoT ${pct(r.format)} · vs SC ${interval(r.vsSC)}`})),
    ];
    forest("#copilot-transfer", rows, {domain: [-22, 6], left: 160, right: 130, rowHeight: 24, axisLabel: "Transferred design minus format-CoT on the new worker (F1)"});
  }
  makeTable("#copilot-phase2", ["Rep", "Selected (gen)", "Val", "Test", "vs SC", "vs format-CoT", "Calls/q", "Credits/q"],
    cp.phase2.map(r => [r.rep, r.selected, pct(r.validation), pct(r.test), interval(r.vsSC), interval(r.vsFormat), r.calls, r.credits]),
    {activate: i => openCopilot(`cp2_claude-haiku-5.5_drop_claude-haiku-5.5_${cp.phase2[i].rep}`)});
  {
    const rows = [...cp.spend.filter(r => r.item !== "Total"), {item: "GPT-6 Luna replication", credits: Math.round(luna.credits)}];
    const {svg, width} = chart("#copilot-spend", 30 + rows.length * 24, 380);
    const x = d3.scaleLinear().domain([0, d3.max(rows, r => r.credits)]).range([250, width - 60]);
    rows.forEach((r, i) => {
      const yy = 14 + i * 24;
      text(svg, 240, yy + 4, r.item.length > 44 ? r.item.slice(0, 42) + "…" : r.item, "chart-label", "end");
      svg.append("rect").attr("x", 250).attr("y", yy - 7).attr("width", Math.max(1, x(r.credits) - 250)).attr("height", 14).attr("rx", 3)
        .attr("fill", r.item.startsWith("Superseded") ? "var(--cp-border-strong)" : "var(--cp-accent)").attr("opacity", .8);
      text(svg, x(r.credits) + 6, yy + 4, d3.format(",")(Math.round(r.credits)), "muted-label");
    });
  }
}
function renderLunaForest() {
  const luna = DATA.copilot.luna, key = state.lunaRef;
  const order = r => (r.designer === "gpt-6-luna" ? 0 : 2) + (r.mode === "seq" ? 0 : 1);
  const rows = [...luna.searches].sort((p, q) => order(p) - order(q) || p.rep.localeCompare(q.rep)).map(r => ({
    group: r.designer === "gpt-6-luna" ? "GPT-6 Luna designs for itself" : "Claude Haiku 5.5 designs for GPT-6 Luna",
    label: `${r.mode === "seq" ? "Sequential" : "Batch-3"} · rep ${r.rep}`, sub: `${r.selected} · test ${pct(r.test)} · ${r.calls} calls/q`, value: r[key],
    onClick: () => openCopilot(`cpl_${r.mode}_${r.designer}_drop_gpt-6-luna_${r.rep}`),
  }));
  luna.effortSearch.forEach(r => rows.push({group: "GPT-6 Luna designs, worker effort fixed", label: `Effort ${r.effort}`, sub: `${r.selected} · test ${pct(r.test)}`, value: r[key],
    onClick: () => openCopilot(`cpl_effort_gpt-6-luna_drop_gpt-6-luna_${r.effort}`)}));
  rows.push({group: "No designer", label: "Random recombination", value: luna.random[key], style: "control", onClick: () => openCopilot("cpl_random_drop_gpt-6-luna")});
  forest("#luna-forest", rows, {domain: [-28, 30], left: 150, right: 140, rowHeight: 24,
    axisLabel: `Selected design minus ${key === "vsSC" ? "Self-Consistency" : "format-CoT"} on 300 test questions (F1)`});
}
