// ---- 06 Failure anatomy -------------------------------------------------------------
function renderFailures() {
  {
    const {svg, width} = chart("#fail-field", 300, 380);
    const columns = 30, gap = 3, cell = Math.min(12, (width - 12) / columns - gap);
    DATA.fieldOrder.forEach((row, index) => {
      const top = index === 0 ? 40 : 150;
      text(svg, 0, top - 18, row.label, "chart-label");
      text(svg, width - 4, top - 18, `${row.broken}/${row.total} below 50% · median ${pct(row.median)}`, "muted-label", "end");
      const g = svg.append("g").datum(row);
      for (let i = 0; i < row.total; i++) g.append("rect").attr("x", (i % columns) * (cell + gap)).attr("y", top + Math.floor(i / columns) * (cell + gap))
        .attr("width", cell).attr("height", cell).attr("rx", 2).attr("fill", i < row.broken ? "var(--cp-danger)" : "var(--cp-border-strong)");
      interactive(g, d => `${d.label}: ${d.broken} of ${d.total} designs below 50% validation\nMedian validation ${pct(d.median)}`);
    });
  }
  {
    const designers = DESIGNER_ORDER.slice(0, 8);
    const exps = ["mmlu", "mgsm", "drop"];
    const {svg, width} = chart("#fail-heat", 36 + designers.length * 34, 380);
    const left = 130, cellW = (width - left - 8) / exps.length;
    exps.forEach((exp, i) => text(svg, left + (i + .5) * cellW, 16, `${exp.toUpperCase()} · < ${DATA.panels[exp].brokenThreshold * 100}${exp === "drop" ? " F1" : "%"}`, "muted-label", "middle"));
    designers.forEach((designer, row) => {
      const yy = 26 + row * 34;
      text(svg, left - 10, yy + 20, designerShort(designer), "chart-label", "end");
      exps.forEach((exp, col) => {
        const cell = DATA.panels[exp].cells.find(c => c.designer === designer);
        const g = svg.append("g");
        g.append("rect").attr("x", left + col * cellW).attr("y", yy).attr("width", cellW - 5).attr("height", 28).attr("rx", 5).attr("fill", "var(--cp-surface-soft)");
        if (!cell) { text(g, left + (col + .5) * cellW - 2, yy + 18, "not run", "muted-label", "middle"); return; }
        const share = cell.broken[0] / cell.broken[1];
        g.append("rect").attr("x", left + col * cellW).attr("y", yy).attr("width", cellW - 5).attr("height", 28).attr("rx", 5).attr("fill", "var(--cp-danger)").attr("opacity", share * .5);
        text(g, left + (col + .5) * cellW - 2, yy + 18, `${cell.broken.join("/")} · ${Math.round(share * 100)}%`, "chart-label", "middle");
        g.datum(cell);
        interactive(g, d => `${designerName(designer)} · ${exp.toUpperCase()}\n${d.broken[0]} of ${d.broken[1]} generated designs below the threshold`);
      });
    });
  }
  {
    const rows = DATA.arcTruncation;
    const {svg, width} = chart("#fail-trunc", 44 + rows.length * 30, 360);
    const x = d3.scaleLinear().domain([0, 60]).range([140, width - 40]);
    xGrid(svg, x, 14 + rows.length * 30, 6, 6);
    rows.forEach((r, i) => {
      const yy = 22 + i * 30;
      text(svg, 130, yy + 4, r.worker, "chart-label", "end");
      svg.append("rect").attr("x", 140).attr("y", yy - 8).attr("height", 16).attr("rx", 3).attr("width", Math.max(2, x(r.share) - 140)).attr("fill", "var(--cp-danger)").attr("opacity", .75);
      if (r.extra) svg.append("rect").attr("x", x(r.share)).attr("y", yy - 8).attr("height", 16).attr("rx", 3).attr("width", x(r.share + r.extra) - x(r.share)).attr("fill", "var(--cp-danger)").attr("opacity", .3);
      text(svg, x(r.share + r.extra) + 6, yy + 4, r.under ? "< 1%" : `${r.share}%${r.extra ? ` + ${r.extra}% missing fields` : ""}`, "muted-label");
    });
    bottomAxis(svg, x, 14 + rows.length * 30, 6, d => `${d}%`);
  }
  {
    const rows = DATA.copilot.parseFix;
    const {svg, width} = chart("#fail-parse", 64 + rows.length * 32, 360);
    const x = d3.scaleLinear().domain([70, 100]).range([90, width - 50]);
    xGrid(svg, x, 14 + rows.length * 32, 6, 6);
    rows.forEach((r, i) => {
      const yy = 24 + i * 32;
      const g = svg.append("g").datum(r);
      text(g, 80, yy + 4, r.domain.replace("Haiku CoT", ""), "chart-label", "end");
      g.append("line").attr("x1", x(r.before)).attr("x2", x(r.after)).attr("y1", yy).attr("y2", yy).attr("stroke", "var(--cp-accent)").attr("stroke-width", 2);
      g.append("circle").attr("cx", x(r.before)).attr("cy", yy).attr("r", 5).attr("fill", "var(--cp-surface)").attr("stroke", "var(--cp-text-muted)").attr("stroke-width", 1.5);
      g.append("circle").attr("cx", x(r.after)).attr("cy", yy).attr("r", 5).attr("fill", "var(--cp-accent)");
      text(g, x(r.after) + 9, yy + 4, `${signed(r.after - r.before)}`, "muted-label");
      interactive(g, d => `Claude Haiku 5.5 CoT on ${d.domain}\nBefore parser fix ${pct(d.before)} → after ${pct(d.after)}`);
    });
    bottomAxis(svg, x, 14 + rows.length * 32, 6, d => `${d}%`);
    text(svg, (90 + width - 50) / 2, 58 + rows.length * 32, "CoT score before (hollow) and after (filled) the gateway parser fix", "muted-label", "middle");
  }
}

// ---- 07 Scaffold headroom ------------------------------------------------------------
function renderHeadroom() {
  segmented("#arc-mode", "mode", state.arcMode, value => { state.arcMode = value; renderArcHeadroom(); });
  renderArcHeadroom();
  {
    const rows = DATA.copilot.screen.map(r => ({...r, gain: r.bestScore - r.cot}));
    const {svg, width} = chart("#head-copilot", 30 + rows.length * 22 + 30, 380);
    const x = d3.scaleLinear().domain([-6, 8]).range([190, width - 50]);
    const bottom = 16 + rows.length * 22;
    xGrid(svg, x, bottom, 6, 7);
    svg.append("line").attr("x1", x(0)).attr("x2", x(0)).attr("y1", 6).attr("y2", bottom).attr("stroke", "var(--cp-border-strong)").attr("stroke-dasharray", "4 4");
    svg.append("rect").attr("x", x(5)).attr("y", 6).attr("width", x(8) - x(5)).attr("height", bottom - 6).attr("fill", "var(--cp-accent-soft)");
    text(svg, x(6.5), 16, "CoT + 5", "muted-label accent-label", "middle");
    rows.forEach((r, i) => {
      const yy = 18 + i * 22;
      const g = svg.append("g").datum(r);
      text(g, 180, yy + 4, `${r.domain} · ${r.worker}`, "chart-label", "end");
      g.append("line").attr("x1", x(0)).attr("x2", x(r.gain)).attr("y1", yy).attr("y2", yy).attr("stroke", "var(--cp-border-strong)");
      g.append("circle").attr("cx", x(r.gain)).attr("cy", yy).attr("r", 5).attr("fill", "var(--cp-accent)");
      text(g, width - 4, yy + 4, `${signed(r.gain)}`, "muted-label", "end");
      interactive(g, d => `${d.domain} · ${d.worker}\nCoT ${pct(d.cot)} · best seed ${d.best}\n${d.count.join("/")} seeds at CoT + 5 · ${d.credits} credits`);
    });
    bottomAxis(svg, x, bottom, 7, d => d > 0 ? `+${d}` : d);
    text(svg, (190 + width - 50) / 2, bottom + 34, "Best non-CoT seed minus CoT (points; DROP in F1)", "muted-label", "middle");
  }
  renderSeedScreen("mgsm");
  renderSeedScreen("drop");
  makeTable("#head-workers", ["Worker", "MGSM bare", "MGSM CoT", "MMLU CoT"],
    DATA.reported.workers.rows.map(r => [r.worker.replace(/\*/g, ""), ...r.cells.map(c => c.replace(/\*/g, ""))]));
  makeTable("#head-shots", ["Designer", "Total / active B", "Usable / 6", "Agents / design", "Output tokens", "Unusable because"],
    DATA.reported.firstShots.rows.map(r => [r.name, `${r.totalB} / ${r.activeB}`, r.usable.join("/"), fmt(r.agents), d3.format(",")(r.tokens), r.failure]));
}
function renderArcHeadroom() {
  const k4 = Object.fromEntries(DATA.reported.arc4k.rows.map(r => [r.worker.split(" (")[0], r]));
  const native = DATA.reported.arcNative.rows;
  const best = r => Math.max(r.refine, r.debate, r.sc, r.qd);
  const rows = native.map(r => {
    const key = r.worker.split(" (")[0];
    const old = Object.entries(k4).find(([name]) => name.startsWith(key.replace("Nemotron-3-Nano", "Nemotron-3-Nano")))?.[1] || k4[key];
    return {worker: key, k4: old ? (state.arcMode === "cot" ? old.cot : best(old)) : null, native: r.worker.startsWith("Phi-4") ? null : (state.arcMode === "cot" ? r.cot : best(r)), phi: r.worker.startsWith("Phi-4")};
  });
  const mistral = k4["Mistral-7B-v0.2"];
  if (mistral) rows.push({worker: "Mistral-7B-v0.2", k4: state.arcMode === "cot" ? mistral.cot : best(mistral), native: null, phi: true});
  const {svg, width} = chart("#head-arc", 40 + rows.length * 34, 380);
  const x = d3.scaleLinear().domain([0, 100]).range([150, width - 40]);
  const bottom = 18 + rows.length * 34;
  xGrid(svg, x, bottom, 6, 5);
  rows.forEach((r, i) => {
    const yy = 22 + i * 34;
    const g = svg.append("g").datum(r);
    text(g, 140, yy + 4, r.worker, "chart-label", "end");
    if (r.k4 != null && r.native != null) g.append("line").attr("x1", x(r.k4)).attr("x2", x(r.native)).attr("y1", yy).attr("y2", yy).attr("stroke", "var(--cp-accent)").attr("stroke-width", 2);
    if (r.k4 != null) g.append("circle").attr("cx", x(r.k4)).attr("cy", yy).attr("r", 5).attr("fill", "var(--cp-surface)").attr("stroke", "var(--cp-text-muted)").attr("stroke-width", 1.5);
    if (r.native != null) g.append("circle").attr("cx", x(r.native)).attr("cy", yy).attr("r", 5).attr("fill", "var(--cp-accent)");
    text(g, width - 4, yy + 4, r.native != null ? `${fmt(r.k4)} → ${fmt(r.native)}` : `${fmt(r.k4)} (no reasoning mode)`, "muted-label", "end");
    interactive(g, d => `${d.worker} · ${state.arcMode === "cot" ? "CoT" : "best seed"}\n4k JSON ${pct(d.k4)}${d.native != null ? ` → native ${pct(d.native)}` : ""}`);
  });
  bottomAxis(svg, x, bottom, 5, d => `${d}%`);
}
function renderSeedScreen(task) {
  const {svg, width} = chart(`#head-${task}`, 300, 420);
  const x = d3.scaleLinear().domain([0, 100]).range([130, width - 60]);
  const rows = DATA.reported.seedScreen.rows;
  const y = d3.scalePoint().domain(rows.map(d => d.worker)).range([34, 230]);
  xGrid(svg, x, 256, 18);
  rows.forEach(row => {
    const data = row[task], yy = y(row.worker), g = svg.append("g").datum(row);
    text(g, 120, yy + 4, row.worker, "chart-label", "end");
    g.append("line").attr("x1", x(data.cot)).attr("x2", x(data.best)).attr("y1", yy).attr("y2", yy).attr("stroke", "var(--cp-accent)").attr("stroke-width", 2);
    g.append("circle").attr("cx", x(data.cot)).attr("cy", yy).attr("r", 5).attr("fill", "var(--cp-surface)").attr("stroke", "var(--cp-text-muted)").attr("stroke-width", 1.5);
    g.append("circle").attr("cx", x(data.best)).attr("cy", yy).attr("r", 5).attr("fill", "var(--cp-accent)");
    text(g, width - 2, yy + 4, `${data.count.join("/")} seeds`, "muted-label", "end");
    interactive(g, d => `${d.worker} · ${task.toUpperCase()}\nCoT ${fmt(d[task].cot)}, best seed ${fmt(d[task].best)} (${signed(d[task].best - d[task].cot)})\n${d[task].count.join("/")} seeds at CoT + 5`);
  });
  bottomAxis(svg, x, 256, 5);
  text(svg, (130 + width - 60) / 2, 292, task === "mgsm" ? "Accuracy (%)" : "F1 × 100", "muted-label", "middle");
}
