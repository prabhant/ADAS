/* 05_views.js — Landscape, Search Trajectories, Genealogy & Motifs, Design Map & Atlas, and Slide-out Drawer. */

function diamondSymbol(size = 95) {
  return d3.symbol().type(d3.symbolDiamond).size(size)();
}

function makeChartSvg(parentNode, width, height, margin) {
  const w = Math.max(180, width - margin.left - margin.right);
  const h = Math.max(120, height - margin.top - margin.bottom);
  const svg = d3.select(parentNode).append("svg")
    .attr("width", width)
    .attr("height", height)
    .attr("viewBox", `0 0 ${width} ${height}`);
  const g = svg.append("g").attr("transform", `translate(${margin.left},${margin.top})`);
  return { svg, g, w, h };
}

function drawAxes(g, x, y, w, h, xLabel, yLabel, opts = {}) {
  g.append("g").attr("class", "gridline")
    .call(d3.axisLeft(y).ticks(opts.yTicks || 6).tickSize(-w).tickFormat(""));
  g.append("g").attr("class", "axis").attr("transform", `translate(0,${h})`)
    .call(d3.axisBottom(x).ticks(opts.xTicks || 7, opts.xFormat));
  g.append("g").attr("class", "axis")
    .call(d3.axisLeft(y).ticks(opts.yTicks || 6).tickFormat(v => v + "%"));
  if (xLabel) {
    g.append("text").attr("class", "axis-label")
      .attr("x", w).attr("y", h + 36).attr("text-anchor", "end").text(xLabel);
  }
  if (yLabel) {
    g.append("text").attr("class", "axis-label")
      .attr("transform", "rotate(-90)").attr("x", 0).attr("y", -42).attr("text-anchor", "end").text(yLabel);
  }
}

/* ---------------- Tab 02: Landscape & Winners ---------------- */

const LANDSCAPE_X_OPTS = [
  { value: "calls", label: "LLM calls / question", get: d => d.calls, log: true },
  { value: "tokens", label: "Tokens / question", get: d => d.tokens, log: true },
  { value: "gen", label: "Generation", get: d => d.seed ? 0 : Number(d.generation || 0), log: false },
  { value: "statements", label: "Code size (statements)", get: d => d.flags && d.flags.statements, log: false },
  { value: "roles", label: "Distinct agent roles", get: d => d.flags && d.flags.roles, log: false },
];

function renderLandscape(root) {
  const allExp = visibleDesignsInExp(S.experiment);
  let xSpec = LANDSCAPE_X_OPTS.find(o => o.value === S.landscapeX) || LANDSCAPE_X_OPTS[0];
  if (!allExp.some(d => !d.seed && xSpec.get(d) != null)) {
    xSpec = LANDSCAPE_X_OPTS.find(o => o.value === "gen");
  }

  const card = d3.select(root).append("div").attr("class", "card");
  const head = card.append("div").attr("class", "card-head");
  const hLeft = head.append("div");
  hLeft.append("h2").text(`Design Cost–Score Landscape · ${expInfo().label}`);
  hLeft.append("p").attr("class", "desc").html(
    `Every discovered agent in <b>${esc(expInfo().label)}</b> (worker: ${esc(expInfo().worker)}). ` +
    `Hollow diamonds mark hand-designed seed scaffolds; dashed curve traces the Pareto frontier. Click any point to inspect its D3 architecture.`
  );

  const opts = head.append("div").attr("class", "card-opts");
  opts.append("span").attr("class", "small muted").text("X-axis");
  const xSel = opts.append("select").on("change", function () {
    S.landscapeX = this.value;
    rerender();
  });
  LANDSCAPE_X_OPTS.forEach(o => {
    xSel.append("option").attr("value", o.value).property("selected", xSpec.value === o.value).text(o.label);
  });

  const focusLbl = opts.append("label").attr("class", "small muted").style("cursor", "pointer");
  focusLbl.append("input").attr("type", "checkbox").property("checked", S.landscapeFocus)
    .on("change", function () { S.landscapeFocus = this.checked; rerender(); });
  focusLbl.append("span").text(" Focus competitive range");

  const points = allExp.filter(d => scoreOrFallback(d) != null && xSpec.get(d) != null);
  const seeds = points.filter(d => d.seed);
  const evolved = points.filter(d => !d.seed);

  const boxW = card.node().clientWidth - 34 || 860;
  const margin = { top: 16, right: 26, bottom: 44, left: 56 };
  const { g, w, h } = makeChartSvg(card.node(), boxW, 440, margin);

  const xVals = points.map(xSpec.get).filter(v => v != null && (!xSpec.log || v > 0));
  const x = xSpec.log && xVals.length
    ? d3.scaleLog().domain([Math.max(0.4, d3.min(xVals) * 0.82), d3.max(xVals) * 1.22]).range([0, w]).clamp(true)
    : d3.scaleLinear().domain([-0.5, (d3.max(points, xSpec.get) || 30) + 1]).range([0, w]);

  const yVals = points.map(scoreOrFallback);
  let yMin = Math.max(0, (d3.min(yVals) ?? 0) - 4);
  const yMax = Math.min(100, (d3.max(yVals) ?? 100) + 3);
  if (S.landscapeFocus && seeds.length) {
    const seedFloor = (d3.min(seeds, scoreOrFallback) ?? yMin) - 10;
    yMin = Math.max(yMin, seedFloor);
  }
  const y = d3.scaleLinear().domain([yMin, yMax]).nice().range([h, 0]).clamp(true);

  drawAxes(g, x, y, w, h, xSpec.label, metricLabel(), { xFormat: xSpec.log ? "~s" : "d" });

  // Pareto frontier (when x is cost/size, lower x & higher y dominates)
  if (xSpec.value !== "gen" && points.length > 1) {
    const validCost = points.filter(d => xSpec.get(d) > 0)
      .sort((a, b) => xSpec.get(a) - xSpec.get(b) || scoreOrFallback(b) - scoreOrFallback(a));
    const front = [];
    let bestSoFar = -Infinity;
    for (const p of validCost) {
      const sc = scoreOrFallback(p);
      if (sc > bestSoFar + 1e-6) {
        front.push(p);
        bestSoFar = sc;
      }
    }
    if (front.length >= 2) {
      const lineGen = d3.line()
        .curve(d3.curveStepAfter)
        .x(d => x(xSpec.get(d)))
        .y(d => y(scoreOrFallback(d)));
      g.append("path")
        .datum(front)
        .attr("d", lineGen)
        .attr("fill", "none")
        .attr("stroke", "var(--good)")
        .attr("stroke-width", 1.8)
        .attr("stroke-dasharray", "5 4")
        .attr("opacity", 0.8);
    }
  }

  // Evolved points
  g.append("g").selectAll("circle")
    .data(evolved)
    .join("circle")
    .attr("class", d => "dot" + (d.id === S.selected ? " sel" : ""))
    .attr("cx", d => x(Math.max(xSpec.log ? 0.4 : -0.5, xSpec.get(d))))
    .attr("cy", d => y(scoreOrFallback(d)))
    .attr("r", d => d.selected ? 6.2 : 4.4)
    .attr("fill", d => designerColor(d.designer))
    .attr("fill-opacity", d => d.selected ? 0.96 : 0.75)
    .on("mouseenter", (ev, d) => {
      showTip(ev, `<b>${esc(d.name)}</b>${d.selected ? " ★" : ""}<br>` +
        `${esc(designerName(d.designer))} · gen ${d.generation}<br>` +
        `Val: <b>${fmtPct(d.validation)}</b> · Test: <b>${fmtPct(d.test)}</b><br>` +
        `${esc(xSpec.label)}: <b>${fmtNum(xSpec.get(d))}</b>`);
    })
    .on("mousemove", moveTip)
    .on("mouseleave", hideTip)
    .on("click", (ev, d) => openDrawer(d.id));

  // Deduplicated seed markers (mean across cells in panel)
  const seedGroups = d3.groups(seeds, s => s.name).map(([name, arr]) => ({
    name,
    rep: arr[0],
    xVal: d3.mean(arr, xSpec.get),
    yVal: d3.mean(arr, scoreOrFallback),
  })).filter(s => s.xVal != null && s.yVal != null);

  g.append("g").selectAll("path")
    .data(seedGroups)
    .join("path")
    .attr("class", "seedmark")
    .attr("transform", s => `translate(${x(Math.max(xSpec.log ? 0.4 : 0, s.xVal))},${y(s.yVal)})`)
    .attr("d", diamondSymbol(95))
    .on("mouseenter", (ev, s) => {
      showTip(ev, `<b>Seed · ${esc(s.name)}</b><br>Mean score: <b>${fmtPct(s.yVal)}</b><br>${esc(xSpec.label)}: <b>${fmtNum(s.xVal)}</b>`);
    })
    .on("mousemove", moveTip)
    .on("mouseleave", hideTip)
    .on("click", (ev, s) => openDrawer(s.rep.id));

  // Forest plot + Cell Winners Leaderboard
  const cellsHere = ATLAS.cells.filter(c => c.experiment === S.experiment && !S.hiddenDesigners.has(c.designer));
  const withCI = cellsHere.filter(c => c.vsStrongest != null);
  if (withCI.length) {
    renderForestCard(root, withCI);
  }
  renderWinnersTable(root, cellsHere);
}

function renderForestCard(root, cellsWithCI) {
  const card = d3.select(root).append("div").attr("class", "card");
  const refName = cellsWithCI[0].strongestName || "Strongest Seed";
  card.append("h2").text(`Validation-Selected Winners vs ${refName} (95% Paired Bootstrap CI)`);
  card.append("p").attr("class", "desc").text(
    "Paired bootstrap contrast on held-out test items for each cell's validation-selected design. Green intervals clear zero; red intervals fall below the seed."
  );

  const rows = [...cellsWithCI].sort((a, b) => (b.vsStrongest.estimate || 0) - (a.vsStrongest.estimate || 0));
  const boxW = card.node().clientWidth - 34 || 820;
  const rowH = 30;
  const margin = { top: 14, right: 150, bottom: 34, left: 210 };
  const { g, w, h } = makeChartSvg(card.node(), boxW, margin.top + margin.bottom + rows.length * rowH, margin);

  const lo = Math.min(-4, d3.min(rows, r => r.vsStrongest.low) - 1.5);
  const hi = Math.max(4, d3.max(rows, r => r.vsStrongest.high) + 1.5);
  const x = d3.scaleLinear().domain([lo, hi]).nice().range([0, w]);
  const y = d3.scaleBand().domain(rows.map(r => r.cell)).range([0, h]).padding(0.24);

  g.append("line")
    .attr("x1", x(0)).attr("x2", x(0)).attr("y1", 0).attr("y2", h)
    .attr("stroke", "var(--ink-soft)").attr("stroke-dasharray", "4 3");

  g.append("g").attr("class", "axis").attr("transform", `translate(0,${h})`)
    .call(d3.axisBottom(x).ticks(7).tickFormat(v => (v > 0 ? "+" : "") + v + " pp"));

  const rg = g.selectAll("g.frow").data(rows).join("g")
    .attr("class", "frow")
    .attr("transform", r => `translate(0,${y(r.cell) + y.bandwidth() / 2})`)
    .style("cursor", "pointer")
    .on("click", (ev, r) => openDrawer(r.selected));

  rg.append("text").attr("x", -10).attr("y", 4).attr("text-anchor", "end")
    .style("font-size", "12px").style("font-weight", 550)
    .style("fill", r => designerColor(r.designer))
    .text(r => trunc(r.label, 28));

  const ciCol = r => r.vsStrongest.low > 0 ? "var(--good)" : r.vsStrongest.high < 0 ? "var(--bad)" : "var(--accent)";
  rg.append("line")
    .attr("x1", r => x(r.vsStrongest.low)).attr("x2", r => x(r.vsStrongest.high))
    .attr("y1", 0).attr("y2", 0).attr("stroke", ciCol).attr("stroke-width", 2.4);
  rg.append("circle")
    .attr("cx", r => x(r.vsStrongest.estimate)).attr("cy", 0).attr("r", 4.8)
    .attr("fill", ciCol);
  rg.append("text")
    .attr("x", w + 10).attr("y", 4).style("font-size", "11.5px")
    .text(r => `${r.vsStrongest.estimate >= 0 ? "+" : ""}${r.vsStrongest.estimate.toFixed(1)} [${r.vsStrongest.low.toFixed(1)}, ${r.vsStrongest.high.toFixed(1)}]`);
}

function renderWinnersTable(root, cells) {
  const card = d3.select(root).append("div").attr("class", "card");
  card.append("h2").text("Search Cells & Validation-Selected Winners");
  const tbl = card.append("table").attr("class", "data-table");
  tbl.append("thead").append("tr").html(`
    <th class="l">Cell / Designer</th>
    <th class="l">Selected Winner</th>
    <th>Gen</th>
    <th>Val</th>
    <th>Test</th>
    <th>vs Seed</th>
    <th>Roles</th>
    <th class="l">Action</th>
  `);
  const tbody = tbl.append("tbody");
  [...cells].sort((a, b) => (b.test ?? b.validation ?? 0) - (a.test ?? a.validation ?? 0)).forEach(c => {
    const win = designById.get(c.selected);
    const vs = c.vsStrongest ? fmtPP(c.vsStrongest.estimate) : "–";
    const vsCls = c.vsStrongest ? (c.vsStrongest.low > 0 ? "pos" : c.vsStrongest.high < 0 ? "neg" : "") : "";
    const tr = tbody.append("tr").attr("class", "clickable").on("click", () => openDrawer(c.selected));
    tr.html(`
      <td class="l"><span style="color:${designerColor(c.designer)};font-weight:600">${esc(c.label)}</span></td>
      <td class="l"><b>${esc(c.selectedName || "–")}</b></td>
      <td>${esc(c.selectedGeneration)} / ${c.generations}</td>
      <td>${fmtPct(c.validation)}</td>
      <td><b>${fmtPct(c.test)}</b></td>
      <td class="${vsCls}">${vs}</td>
      <td>${win && win.flags ? win.flags.roles : "–"}</td>
      <td class="l"><a class="dlink small" data-studio="${esc(c.selected)}">Open in Studio →</a></td>
    `);
    tr.select("[data-studio]").on("click", ev => {
      ev.stopPropagation();
      selectDesignInStudio(c.selected);
    });
  });
}

/* ---------------- Tab 03: Search Trajectories ---------------- */

function incumbentTrajectory(cellId) {
  const items = (designsByCell.get(cellId) || [])
    .filter(d => !d.seed && d.validation != null)
    .sort((a, b) => Number(a.generation) - Number(b.generation));
  const path = [];
  let best = null;
  for (const d of items) {
    if (!best || d.validation > best.validation + 1e-9) best = d;
    path.push({ gen: Number(d.generation), design: best });
  }
  return path;
}

function renderTrajectories(root) {
  const cells = ATLAS.cells.filter(c => c.experiment === S.experiment && !S.hiddenDesigners.has(c.designer));
  if (!cells.length) {
    d3.select(root).append("div").attr("class", "card").text("No visible search runs in this collection.");
    return;
  }

  const card = d3.select(root).append("div").attr("class", "card");
  card.append("h2").text(`Deployed Incumbent Trajectories · ${expInfo().label}`);
  card.append("p").attr("class", "desc").html(
    `Step curves follow the design with the highest <b>validation</b> score up to each generation (what ADAS would deploy), plotted at its <b>${S.metric}</b> score.`
  );

  const trajectories = cells.map(c => ({ cell: c, path: incumbentTrajectory(c.cell) })).filter(t => t.path.length > 0);
  const maxGen = d3.max(trajectories, t => d3.max(t.path, p => p.gen)) || 30;
  const allTrajectoryScores = trajectories.flatMap(t => t.path.map(p => scoreOrFallback(p.design))).filter(v => v != null);

  const boxW = card.node().clientWidth - 34 || 860;
  const margin = { top: 14, right: 155, bottom: 42, left: 56 };
  const { g, w, h } = makeChartSvg(card.node(), boxW, 360, margin);

  const x = d3.scaleLinear().domain([1, maxGen]).range([0, w]);
  const y = d3.scaleLinear()
    .domain([(d3.min(allTrajectoryScores) ?? 20) - 3, Math.min(100, (d3.max(allTrajectoryScores) ?? 90) + 3)])
    .nice().range([h, 0]);

  drawAxes(g, x, y, w, h, "Search Generation", metricLabel(), { xFormat: "d" });

  const line = d3.line()
    .defined(p => scoreOrFallback(p.design) != null)
    .curve(d3.curveStepAfter)
    .x(p => x(p.gen))
    .y(p => y(scoreOrFallback(p.design)));

  const tg = g.selectAll("g.traj").data(trajectories).join("g").attr("class", "traj");
  tg.append("path")
    .attr("fill", "none")
    .attr("stroke", t => designerColor(t.cell.designer))
    .attr("stroke-width", 2.2)
    .attr("d", t => line(t.path));

  tg.selectAll("circle")
    .data(t => t.path.filter((p, i) => i === 0 || p.design !== t.path[i - 1].design).map(p => ({ p, cell: t.cell })))
    .join("circle")
    .attr("class", "dot")
    .attr("cx", o => x(o.p.gen))
    .attr("cy", o => y(scoreOrFallback(o.p.design)))
    .attr("r", 4.2)
    .attr("fill", o => designerColor(o.cell.designer))
    .on("mouseenter", (ev, o) => {
      showTip(ev, `<b>${esc(o.cell.label)}</b> · gen ${o.p.gen}<br>New incumbent: <b>${esc(o.p.design.name)}</b><br>Val ${fmtPct(o.p.design.validation)} · Test ${fmtPct(o.p.design.test)}`);
    })
    .on("mousemove", moveTip)
    .on("mouseleave", hideTip)
    .on("click", (ev, o) => openDrawer(o.p.design.id));

  // Collision-avoided right-edge labels
  const ends = trajectories.map(t => {
    const last = t.path[t.path.length - 1];
    return { t, val: scoreOrFallback(last.design), y: y(scoreOrFallback(last.design) || 0) };
  }).sort((a, b) => a.y - b.y);
  for (let i = 1; i < ends.length; i++) ends[i].y = Math.max(ends[i].y, ends[i - 1].y + 13);
  g.append("g").selectAll("text").data(ends).join("text")
    .attr("x", w + 8).attr("y", e => e.y + 4)
    .style("font-size", "11px").style("fill", e => designerColor(e.t.cell.designer))
    .text(e => `${trunc(designerName(e.t.cell.designer), 14)} ${fmtPct(e.val)}`);

  // Small Multiples per search cell
  const smCard = d3.select(root).append("div").attr("class", "card");
  smCard.append("h2").text("Every Proposal Across Generations (Small Multiples)");
  smCard.append("p").attr("class", "desc").text("Filled dots show each generation's proposal; shaded grey band spans the hand-designed seeds in that cell. Click any dot to inspect.");
  const grid = smCard.append("div").attr("class", "grid2");

  const allScores = visibleDesignsInExp(S.experiment).map(scoreOrFallback).filter(v => v != null);
  const sharedDom = [Math.max(0, (d3.min(allScores) ?? 0) - 4), Math.min(100, (d3.max(allScores) ?? 100) + 3)];

  cells.forEach(c => {
    const box = grid.append("div");
    box.append("div").style("font-weight", 600).style("color", designerColor(c.designer))
      .text(`${c.label} (${c.generations} gens)`);
    const items = designsByCell.get(c.cell) || [];
    const seeds = items.filter(d => d.seed && scoreOrFallback(d) != null);
    const ev = items.filter(d => !d.seed && scoreOrFallback(d) != null);
    const cw = box.node().clientWidth || 420;
    const { g: sg, w: sw, h: sh } = makeChartSvg(box.node(), cw, 195, { top: 8, right: 14, bottom: 28, left: 44 });
    const sx = d3.scaleLinear().domain([1, Math.max(maxGen, d3.max(ev, d => Number(d.generation)) || 15)]).range([0, sw]);
    const sy = d3.scaleLinear().domain(sharedDom).nice().range([sh, 0]);
    drawAxes(sg, sx, sy, sw, sh, null, null, { xTicks: 5, yTicks: 4, xFormat: "d" });

    if (seeds.length) {
      const ext = d3.extent(seeds, scoreOrFallback);
      sg.append("rect")
        .attr("x", 0).attr("width", sw)
        .attr("y", sy(ext[1])).attr("height", Math.max(2, sy(ext[0]) - sy(ext[1])))
        .attr("fill", "var(--seed)").attr("opacity", 0.16);
    }
    const inc = incumbentTrajectory(c.cell);
    if (inc.length) {
      sg.append("path")
        .datum(inc)
        .attr("fill", "none").attr("stroke", designerColor(c.designer)).attr("stroke-width", 1.6)
        .attr("d", d3.line().defined(p => scoreOrFallback(p.design) != null).curve(d3.curveStepAfter).x(p => sx(p.gen)).y(p => sy(scoreOrFallback(p.design))));
    }
    sg.selectAll("circle").data(ev).join("circle")
      .attr("class", d => "dot" + (d.id === S.selected ? " sel" : ""))
      .attr("cx", d => sx(Number(d.generation)))
      .attr("cy", d => sy(scoreOrFallback(d)))
      .attr("r", d => d.selected ? 5 : 3.6)
      .attr("fill", designerColor(c.designer))
      .on("mouseenter", (ev0, d) => showTip(ev0, `<b>g${d.generation} · ${esc(d.name)}</b><br>Val ${fmtPct(d.validation)} · Test ${fmtPct(d.test)}`))
      .on("mousemove", moveTip)
      .on("mouseleave", hideTip)
      .on("click", (ev0, d) => openDrawer(d.id));
  });
}

/* ---------------- Tab 04: Genealogy & Motifs ---------------- */

function renderLineageView(root) {
  const cells = ATLAS.cells.filter(c => c.experiment === S.experiment);
  if (!cells.length) {
    d3.select(root).append("div").attr("class", "card").text("No cells available.");
    return;
  }
  if (!cells.find(c => c.cell === S.lineageCell)) S.lineageCell = cells[0].cell;
  const cell = cellById.get(S.lineageCell);
  const items = designsByCell.get(cell.cell) || [];

  const card = d3.select(root).append("div").attr("class", "card");
  const head = card.append("div").attr("class", "card-head");
  const hLeft = head.append("div");
  hLeft.append("h2").text(`Design Genealogy Tree · ${cell.label}`);
  hLeft.append("p").attr("class", "desc").html(
    "Links each discovered agent to its closest earlier archive entry by <b>canonical AST 4-gram Jaccard similarity</b>, or to the predecessor <b>explicitly named in the designer's rationale</b> (dashed where falling back to code similarity)."
  );

  const opts = head.append("div").attr("class", "card-opts");
  const cSel = opts.append("select").on("change", function () { S.lineageCell = this.value; rerender(); });
  cells.forEach(c => {
    cSel.append("option").attr("value", c.cell).property("selected", c.cell === cell.cell).text(`${c.label} (${c.cell})`);
  });

  const modeSeg = opts.append("div").node();
  segControl(modeSeg, [
    { value: "struct", label: "AST Code Similarity" },
    { value: "explicit", label: "Named in Rationale" },
  ], S.lineageMode, v => { S.lineageMode = v; rerender(); });

  const idSet = new Set(items.map(d => d.id));
  const parentSpec = d => {
    if (d.seed) return { id: "__root__", fallback: false };
    if (S.lineageMode === "explicit" && d.parentExplicit && idSet.has(d.parentExplicit)) {
      return { id: d.parentExplicit, fallback: false };
    }
    if (d.parent && idSet.has(d.parent)) {
      return { id: d.parent, fallback: S.lineageMode === "explicit" };
    }
    return { id: "__root__", fallback: true };
  };

  const stratRows = [{ id: "__root__", parentId: null }].concat(items.map(d => {
    const p = parentSpec(d);
    return { id: d.id, parentId: p.id, fallback: p.fallback, design: d };
  }));
  const treeRoot = d3.stratify().id(r => r.id).parentId(r => r.parentId)(stratRows);
  treeRoot.sort((a, b) => {
    const ga = a.data.design ? (a.data.design.seed ? -1 : Number(a.data.design.generation)) : -2;
    const gb = b.data.design ? (b.data.design.seed ? -1 : Number(b.data.design.generation)) : -2;
    return ga - gb;
  });

  const ordered = [];
  treeRoot.eachBefore(n => { if (n.id !== "__root__") ordered.push(n); });
  ordered.forEach((n, idx) => { n.rowIdx = idx; });

  const maxGen = d3.max(items.filter(d => !d.seed), d => Number(d.generation)) || 25;
  const rowH = 22;
  const boxW = card.node().clientWidth - 34 || 860;
  const margin = { top: 26, right: 230, bottom: 28, left: 60 };
  const { g, w, h } = makeChartSvg(card.node(), boxW, margin.top + margin.bottom + ordered.length * rowH, margin);

  const x = d3.scaleLinear().domain([0, maxGen]).range([0, w]);
  const xOf = n => n.data.design.seed ? x(0) : x(Number(n.data.design.generation));
  const yOf = n => n.rowIdx * rowH + rowH / 2;

  g.append("g").attr("class", "axis").attr("transform", `translate(0,${h})`)
    .call(d3.axisBottom(x).ticks(10).tickFormat(v => v === 0 ? "Seeds" : `g${v}`));

  const scores = items.map(scoreOrFallback).filter(v => v != null);
  const colorScale = d3.scaleSequential(d3.interpolateViridis)
    .domain([d3.min(scores) ?? 0, d3.max(scores) ?? 100]);

  const links = ordered.filter(n => n.parent && n.parent.id !== "__root__");
  g.append("g").selectAll("path").data(links).join("path")
    .attr("fill", "none")
    .attr("stroke", "var(--muted)")
    .attr("stroke-opacity", 0.55)
    .attr("stroke-width", 1.4)
    .attr("stroke-dasharray", n => n.data.fallback ? "3 3" : null)
    .attr("d", n => {
      const sx = xOf(n.parent), sy = yOf(n.parent);
      const tx = xOf(n), ty = yOf(n);
      const mx = (sx + tx) / 2;
      return `M${sx},${sy} C${mx},${sy} ${mx},${ty} ${tx},${ty}`;
    });

  const ng = g.append("g").selectAll("g").data(ordered).join("g")
    .attr("transform", n => `translate(${xOf(n)},${yOf(n)})`)
    .style("cursor", "pointer")
    .on("mouseenter", (ev, n) => {
      const d = n.data.design;
      showTip(ev, `<b>${esc(d.name)}</b><br>${d.seed ? "Seed" : "Gen " + d.generation} · Val ${fmtPct(d.validation)} · Test ${fmtPct(d.test)}` +
        (d.parentSim != null ? `<br>Parent AST Jaccard: <b>${d.parentSim}</b>` : ""));
    })
    .on("mousemove", moveTip)
    .on("mouseleave", hideTip)
    .on("click", (ev, n) => openDrawer(n.data.design.id));

  ng.each(function (n) {
    const d = n.data.design;
    const el = d3.select(this);
    const sc = scoreOrFallback(d);
    if (d.seed) {
      el.append("path").attr("d", diamondSymbol(70)).attr("fill", "var(--panel)").attr("stroke", "var(--seed)").attr("stroke-width", 1.8);
    } else {
      el.append("circle").attr("r", d.selected ? 5.6 : 4.2)
        .attr("fill", sc != null ? colorScale(sc) : designerColor(d.designer))
        .attr("stroke", d.selected ? "var(--ink)" : "var(--panel)")
        .attr("stroke-width", d.selected ? 2 : 1);
    }
    el.append("text")
      .attr("x", 9).attr("y", 3.5)
      .style("font-size", "11px")
      .style("font-weight", d.selected ? 650 : 400)
      .text(`${d.selected ? "★ " : ""}${d.seed ? "seed: " : `g${d.generation} `}${trunc(d.name, 28)} (${fmtPct(sc)})`);
  });

  // Motif Stepping-Stone Timeline Matrix
  renderMotifTimelineCard(root, cell, items);
}

function renderMotifTimelineCard(root, cell, items) {
  const evolved = items.filter(d => !d.seed).sort((a, b) => Number(a.generation) - Number(b.generation));
  if (!evolved.length) return;
  const motifs = ATLAS.motifNames || Object.keys(MOTIF_LABELS);

  const card = d3.select(root).append("div").attr("class", "card");
  card.append("h2").text(`Stepping-Stone Motif Timeline · ${cell.label}`);
  card.append("p").attr("class", "desc").html(
    "Rows show the 8 ADAS building-block motifs across generations (coloured by score). Outlined cells mark a motif's <b>first appearance</b>; motifs reused ≥2 times afterwards are marked as <b>stepping stones (★)</b>."
  );

  const firstGen = {}, reuseCount = {};
  for (const d of evolved) {
    for (const m of (d.motifs || [])) {
      if (firstGen[m] == null) firstGen[m] = d.generation;
      else reuseCount[m] = (reuseCount[m] || 0) + 1;
    }
  }

  const rowH = 24;
  const boxW = card.node().clientWidth - 34 || 860;
  const margin = { top: 12, right: 20, bottom: 34, left: 175 };
  const { g, w, h } = makeChartSvg(card.node(), boxW, margin.top + margin.bottom + motifs.length * rowH, margin);

  const gens = evolved.map(d => String(d.generation));
  const x = d3.scaleBand().domain(gens).range([0, w]).padding(0.1);
  const y = d3.scaleBand().domain(motifs).range([0, h]).padding(0.12);
  const scores = evolved.map(scoreOrFallback).filter(v => v != null);
  const color = d3.scaleSequential(d3.interpolateViridis).domain([d3.min(scores) ?? 0, d3.max(scores) ?? 100]);

  g.append("g").selectAll("text").data(motifs).join("text")
    .attr("x", -10).attr("y", m => y(m) + y.bandwidth() / 2 + 4).attr("text-anchor", "end")
    .style("font-size", "11.5px")
    .style("font-weight", m => (reuseCount[m] || 0) >= 2 ? 650 : 400)
    .text(m => `${(reuseCount[m] || 0) >= 2 ? "★ " : ""}${MOTIF_LABELS[m] || m}`);

  g.append("g").attr("class", "axis").attr("transform", `translate(0,${h})`)
    .call(d3.axisBottom(x).tickValues(gens.filter((_, i) => gens.length <= 30 || i % 2 === 0)));

  const cellsData = evolved.flatMap(d => motifs.map(m => ({ d, m, on: (d.motifs || []).includes(m) })));
  g.append("g").selectAll("rect").data(cellsData).join("rect")
    .attr("x", c => x(String(c.d.generation)))
    .attr("y", c => y(c.m))
    .attr("width", x.bandwidth())
    .attr("height", y.bandwidth())
    .attr("rx", 3)
    .attr("fill", c => c.on ? color(scoreOrFallback(c.d) ?? 50) : "var(--panel-alt)")
    .attr("stroke", c => c.on && firstGen[c.m] === c.d.generation ? "var(--ink)" : "var(--line)")
    .attr("stroke-width", c => c.on && firstGen[c.m] === c.d.generation ? 1.8 : 0.6)
    .style("cursor", "pointer")
    .on("mouseenter", (ev, c) => {
      showTip(ev, `<b>g${c.d.generation} · ${esc(c.d.name)}</b><br>${esc(MOTIF_LABELS[c.m] || c.m)}: <b>${c.on ? "Present" : "Absent"}</b><br>Score: ${fmtPct(scoreOrFallback(c.d))}`);
    })
    .on("mousemove", moveTip)
    .on("mouseleave", hideTip)
    .on("click", (ev, c) => openDrawer(c.d.id));
}

/* ---------------- Tab 05: Design Space Map & Cross-Panel Motif Atlas ---------------- */

const mapLayoutCache = new Map();

function renderAtlasMapAndHeatmap(root) {
  const card = d3.select(root).append("div").attr("class", "card");
  const head = card.append("div").attr("class", "card-head");
  const hLeft = head.append("div");
  hLeft.append("h2").text(`Design Space Map · ${expInfo().label}`);
  hLeft.append("p").attr("class", "desc").html(
    "<b>Code-Similarity Force Graph</b> links each design to its 4 nearest neighbours by canonical AST 4-gram Jaccard so structural families cluster. " +
    "<b>Structural PCA</b> projects the 12 AST features + 8 motifs onto their top two principal axes."
  );

  const opts = head.append("div").attr("class", "card-opts");
  segControl(opts.append("div").node(), [
    { value: "force", label: "k-NN Code Similarity" },
    { value: "pca", label: "Structural PCA" },
  ], S.mapLayout, v => { S.mapLayout = v; rerender(); });

  segControl(opts.append("div").node(), [
    { value: "designer", label: "Colour: Designer" },
    { value: "score", label: "Colour: Score" },
  ], S.mapColor, v => { S.mapColor = v; rerender(); });

  const pool = visibleDesignsInExp(S.experiment).filter(d => !d.seed || d.canonicalSeed);
  const idSet = new Set(pool.map(d => d.id));
  const links = (ATLAS.neighbours || [])
    .filter(([a, b]) => idSet.has(a) && idSet.has(b))
    .map(([a, b, sim]) => ({ source: a, target: b, sim }));

  const boxW = card.node().clientWidth - 34 || 860;
  const boxH = 470;
  const { svg, g, w, h } = makeChartSvg(card.node(), boxW, boxH, { top: 14, right: 14, bottom: 26, left: 14 });
  const zoomG = g.append("g");
  svg.call(d3.zoom().scaleExtent([0.35, 6]).on("zoom", ev => zoomG.attr("transform", ev.transform)));

  const cacheKey = `${S.experiment}|${S.mapLayout}|${w}x${h}|${pool.length}`;
  let coords = mapLayoutCache.get(cacheKey);
  if (!coords) {
    if (S.mapLayout === "force") {
      const simNodes = pool.map(d => ({ id: d.id, x: w / 2 + (Math.random() - 0.5) * 80, y: h / 2 + (Math.random() - 0.5) * 80 }));
      const sim = d3.forceSimulation(simNodes)
        .force("link", d3.forceLink(links.map(l => Object.assign({}, l))).id(n => n.id).distance(l => 16 + 65 * (1 - l.sim)).strength(l => 0.3 + 0.6 * l.sim))
        .force("charge", d3.forceManyBody().strength(-32).distanceMax(240))
        .force("x", d3.forceX(w / 2).strength(0.055))
        .force("y", d3.forceY(h / 2).strength(0.065))
        .force("collide", d3.forceCollide(6))
        .stop();
      for (let i = 0; i < 320; i++) sim.tick();
      coords = new Map(simNodes.map(n => [n.id, [n.x, n.y]]));
    } else {
      const xs = pool.map(d => (d.pca && d.pca[0]) || 0);
      const ys = pool.map(d => (d.pca && d.pca[1]) || 0);
      const px = d3.scaleLinear().domain(d3.extent(xs)).nice().range([36, w - 36]);
      const py = d3.scaleLinear().domain(d3.extent(ys)).nice().range([h - 30, 30]);
      coords = new Map(pool.map((d, idx) => [d.id, [px(xs[idx]), py(ys[idx])]]));
    }
    mapLayoutCache.set(cacheKey, coords);
  }

  if (S.mapLayout === "force") {
    zoomG.append("g").selectAll("line").data(links).join("line")
      .attr("x1", l => coords.get(l.source)[0]).attr("y1", l => coords.get(l.source)[1])
      .attr("x2", l => coords.get(l.target)[0]).attr("y2", l => coords.get(l.target)[1])
      .attr("stroke", "var(--muted)").attr("stroke-opacity", l => 0.1 + 0.35 * l.sim);
  } else if (ATLAS.pca && ATLAS.pca.explained) {
    const ex = ATLAS.pca.explained;
    g.append("text").attr("class", "axis-label").attr("x", w - 6).attr("y", h + 16).attr("text-anchor", "end")
      .text(`PC1 ${(ex[0] * 100).toFixed(0)}% (${(ATLAS.pca.loadings[0] || []).join(", ")}) · PC2 ${(ex[1] * 100).toFixed(0)}% (${(ATLAS.pca.loadings[1] || []).join(", ")})`);
  }

  const scVals = pool.map(scoreOrFallback).filter(v => v != null);
  const scColor = d3.scaleSequential(d3.interpolateViridis).domain([d3.min(scVals) ?? 0, d3.max(scVals) ?? 100]);
  const fillFn = d => S.mapColor === "score" ? scColor(scoreOrFallback(d) ?? 0) : designerColor(d.designer);

  zoomG.append("g").selectAll("circle").data(pool.filter(d => !d.seed)).join("circle")
    .attr("class", d => "dot" + (d.id === S.selected ? " sel" : ""))
    .attr("cx", d => coords.get(d.id)[0])
    .attr("cy", d => coords.get(d.id)[1])
    .attr("r", d => d.selected ? 6.2 : 4.6)
    .attr("fill", fillFn)
    .on("mouseenter", (ev, d) => showTip(ev, `<b>${esc(d.name)}</b><br>${esc(designerName(d.designer))} · g${d.generation} · ${fmtPct(scoreOrFallback(d))}`))
    .on("mousemove", moveTip)
    .on("mouseleave", hideTip)
    .on("click", (ev, d) => openDrawer(d.id));

  const seedG = zoomG.append("g").selectAll("g").data(pool.filter(d => d.seed)).join("g")
    .attr("transform", d => `translate(${coords.get(d.id)[0]},${coords.get(d.id)[1]})`);
  seedG.append("path").attr("class", "seedmark").attr("d", diamondSymbol(110))
    .on("mouseenter", (ev, d) => showTip(ev, `<b>Seed · ${esc(d.name)}</b><br>${fmtPct(scoreOrFallback(d))}`))
    .on("mousemove", moveTip)
    .on("mouseleave", hideTip)
    .on("click", (ev, d) => openDrawer(d.id));
  seedG.append("text").attr("x", 8).attr("y", 3).style("font-size", "10px").style("fill", "var(--muted)")
    .text(d => trunc(d.name, 18));

  // Cross-Collection Structural Trait Heatmap
  renderTraitHeatmap(root);
}

function renderTraitHeatmap(root) {
  const card = d3.select(root).append("div").attr("class", "card");
  card.append("h2").text("Structural Architecture Traits by Designer (Current Collection)");
  card.append("p").attr("class", "desc").text(
    "Share of discovered designs per designer exhibiting each static dataflow trait (parsed from forward() AST)."
  );

  const traits = ["parallel", "iterative", "routing", "vote", "exec", "answerFirst", "directTask"];
  const evolved = (designsByExp.get(S.experiment) || []).filter(d => !d.seed);
  const byDes = d3.groups(evolved, d => d.designer).map(([des, arr]) => ({
    designer: des,
    label: `${designerName(des)} (n=${arr.length})`,
    arr,
  }));
  if (!byDes.length) return;

  const rowH = 28;
  const boxW = card.node().clientWidth - 34 || 840;
  const margin = { top: 56, right: 20, bottom: 14, left: 170 };
  const { g, w, h } = makeChartSvg(card.node(), boxW, margin.top + margin.bottom + byDes.length * rowH, margin);

  const x = d3.scaleBand().domain(traits).range([0, Math.min(w, traits.length * 108)]).padding(0.08);
  const y = d3.scaleBand().domain(byDes.map(r => r.designer)).range([0, h]).padding(0.1);
  const blue = d3.scaleSequential(d3.interpolateBlues).domain([0, 1]);
  const red = d3.scaleSequential(d3.interpolateOranges).domain([0, 1]);

  g.append("g").selectAll("text").data(traits).join("text")
    .attr("transform", t => `translate(${x(t) + x.bandwidth() / 2},-8) rotate(-22)`)
    .style("font-size", "11px")
    .text(t => FLAG_LABELS[t] || t);

  const rg = g.selectAll("g.hrow").data(byDes).join("g")
    .attr("class", "hrow")
    .attr("transform", r => `translate(0,${y(r.designer)})`);

  rg.append("text").attr("x", -10).attr("y", y.bandwidth() / 2 + 4).attr("text-anchor", "end")
    .style("font-size", "12px").style("font-weight", 600)
    .style("fill", r => designerColor(r.designer))
    .text(r => r.label);

  const cells = rg.selectAll("g.hcell").data(r => traits.map(t => {
    const share = r.arr.filter(d => d.flags && d.flags[t]).length / Math.max(r.arr.length, 1);
    return { r, t, share };
  })).join("g").attr("class", "hcell").attr("transform", c => `translate(${x(c.t)},0)`);

  cells.append("rect")
    .attr("width", x.bandwidth()).attr("height", y.bandwidth()).attr("rx", 4)
    .attr("fill", c => (c.t === "answerFirst" || c.t === "directTask") ? red(c.share) : blue(c.share))
    .on("mouseenter", (ev, c) => showTip(ev, `<b>${esc(c.r.label)}</b> · ${esc(FLAG_LABELS[c.t] || c.t)}<br>${Math.round(c.share * 100)}% of designs`))
    .on("mousemove", moveTip)
    .on("mouseleave", hideTip);

  cells.append("text")
    .attr("x", x.bandwidth() / 2).attr("y", y.bandwidth() / 2 + 4).attr("text-anchor", "middle")
    .style("font-size", "11px")
    .style("fill", c => c.share > 0.52 ? "#ffffff" : "#0f172a")
    .text(c => Math.round(c.share * 100) + "%");
}

/* ---------------- Slide-out Quick Inspector Drawer ---------------- */

const drawerEl = document.getElementById("drawer");
const drawerBody = document.getElementById("drawer-body");

function openDrawer(id) {
  const d = designById.get(id);
  if (!d) return;
  S.selected = d.id;
  updateUrlHash();
  drawerEl.classList.remove("hidden");
  document.body.classList.add("drawer-open");

  const codeEntry = getCodeEntry(d);
  drawerBody.innerHTML = `
    <div class="drawer-head">
      <div>
        <h2 style="margin:0;font-size:17px">${esc(d.name || d.id)}</h2>
        <div class="row" style="margin-top:5px">
          <span class="badge" style="background:${designerColor(d.designer)}">${d.seed ? "Seed" : esc(designerName(d.designer))}</span>
          <span class="badge ghost">${esc(d.experiment)} · ${d.seed ? "initial" : "gen " + d.generation}</span>
          ${d.selected ? `<span class="badge" style="background:var(--good)">★ Winner</span>` : ""}
        </div>
      </div>
      <div class="row">
        <button class="btn sm primary" id="dr-open-studio">Open in Studio</button>
        <button class="btn sm" id="dr-compare-studio">Compare</button>
        <button class="btn sm" id="dr-close">✕</button>
      </div>
    </div>

    <div class="stats-grid" style="margin-bottom:12px">
      <div class="stat-box"><div class="l">Validation</div><div class="v">${fmtPct(d.validation)}</div></div>
      <div class="stat-box"><div class="l">Test</div><div class="v">${fmtPct(d.test)}</div></div>
      <div class="stat-box"><div class="l">Calls / Q</div><div class="v">${fmtNum(d.calls)}</div></div>
      <div class="stat-box"><div class="l">Tokens / Q</div><div class="v">${fmtNum(d.tokens)}</div></div>
    </div>

    <div id="dr-arch"></div>
    <div class="node-inspector" id="dr-node-info">Click any node above to inspect its role &amp; highlight code lines.</div>

    <h3 style="font-size:11.5px;text-transform:uppercase;color:var(--muted);margin:14px 0 6px">Designer Rationale</h3>
    <div class="thought-box">${renderMarkdownLite(codeEntry.thought)}</div>

    <h3 style="font-size:11.5px;text-transform:uppercase;color:var(--muted);margin:14px 0 6px">Python forward(self, taskInfo)</h3>
    <pre class="code-view" id="dr-code"></pre>
  `;

  drawerBody.querySelector("#dr-close").addEventListener("click", closeDrawer);
  drawerBody.querySelector("#dr-open-studio").addEventListener("click", () => selectDesignInStudio(d.id));
  drawerBody.querySelector("#dr-compare-studio").addEventListener("click", () => {
    S.compareMode = true;
    if (S.selected && S.selected !== d.id) S.compareWith = d.id;
    else { S.selected = d.id; S.compareWith = pickDefaultComparison(d); }
    S.tab = "studio";
    closeDrawer();
    rerender();
  });

  const codeEl = drawerBody.querySelector("#dr-code");
  const infoEl = drawerBody.querySelector("#dr-node-info");
  renderCodeBlock(codeEl, codeEntry.code || "");
  renderD3Architecture(drawerBody.querySelector("#dr-arch"), d, {
    compact: true,
    onSelectNode: n => {
      const hl = n ? [...(n.lines || []), ...(n.callLines || [])] : [];
      renderCodeBlock(codeEl, codeEntry.code || "", hl);
      renderNodeInspector(infoEl, n, lines => renderCodeBlock(codeEl, codeEntry.code || "", lines));
    },
  });
}

function closeDrawer() {
  if (drawerEl.classList.contains("hidden")) return;
  drawerEl.classList.add("hidden");
  document.body.classList.remove("drawer-open");
}
