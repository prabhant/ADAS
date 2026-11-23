/* 03_d3_arch.js — Interactive D3.js Sugiyama layered DAG renderer for ADAS agent architectures. */

let archInstanceSeq = 0;

function layoutDesignGraph(graph, direction = "LR") {
  if (!graph || !Array.isArray(graph.nodes) || !graph.nodes.length) {
    return { nodes: [], edges: [], width: 360, height: 180, direction };
  }
  const nodes = graph.nodes.map(n => Object.assign({}, n));
  const byId = new Map(nodes.map(n => [n.id, n]));
  const rawEdges = (graph.edges || [])
    .filter(e => byId.has(e.source) && byId.has(e.target))
    .map(e => Object.assign({}, e));

  const nonSelf = rawEdges.filter(e => e.source !== e.target);
  const outById = d3.group(nonSelf, e => e.source);

  // 1. Cycle breaking rooted at 'task'
  const visitState = new Map();
  const backSet = new Set();
  const ordered = [...nodes].sort((a, b) => {
    const wa = a.id === "task" ? 0 : a.id === "output" ? 2 : 1;
    const wb = b.id === "task" ? 0 : b.id === "output" ? 2 : 1;
    return wa - wb;
  });

  function dfs(id) {
    visitState.set(id, 1);
    for (const e of outById.get(id) || []) {
      const tgt = e.target;
      if (tgt === "task" || visitState.get(tgt) === 1) {
        backSet.add(`${id}-->${tgt}`);
      } else if (!visitState.get(tgt)) {
        dfs(tgt);
      }
    }
    visitState.set(id, 2);
  }
  for (const n of ordered) if (!visitState.get(n.id)) dfs(n.id);

  // 2. Longest-path rank assignment on forward DAG
  const dagEdges = nonSelf.filter(e => !backSet.has(`${e.source}-->${e.target}`) && e.source !== "output");
  const indeg = new Map(nodes.map(n => [n.id, 0]));
  const dagOut = new Map(nodes.map(n => [n.id, []]));
  const dagIn = new Map(nodes.map(n => [n.id, []]));
  for (const e of dagEdges) {
    indeg.set(e.target, indeg.get(e.target) + 1);
    dagOut.get(e.source).push(e.target);
    dagIn.get(e.target).push(e.source);
  }

  const rank = new Map(nodes.map(n => [n.id, n.id === "task" ? 0 : 1]));
  const queue = nodes.filter(n => indeg.get(n.id) === 0).map(n => n.id);
  while (queue.length) {
    const cur = queue.shift();
    for (const nxt of dagOut.get(cur) || []) {
      rank.set(nxt, Math.max(rank.get(nxt), rank.get(cur) + 1));
      indeg.set(nxt, indeg.get(nxt) - 1);
      if (indeg.get(nxt) === 0) queue.push(nxt);
    }
  }
  if (rank.has("task")) rank.set("task", 0);
  const maxAgentRank = d3.max(nodes.filter(n => n.id !== "output"), n => rank.get(n.id)) ?? 0;
  if (rank.has("output")) rank.set("output", maxAgentRank + 1);

  // Compress rank gaps
  const uniqueRanks = [...new Set(rank.values())].sort((a, b) => a - b);
  const rankRemap = new Map(uniqueRanks.map((r, idx) => [r, idx]));
  for (const n of nodes) n.rank = rankRemap.get(rank.get(n.id));

  // 3. Barycentric crossing reduction (8 sweeps)
  const layers = d3.groups(nodes, n => n.rank).sort((a, b) => a[0] - b[0]).map(([, arr]) => arr);
  layers.forEach(layer => layer.forEach((n, idx) => { n.pos = idx; }));
  for (let sweep = 0; sweep < 8; sweep++) {
    const down = sweep % 2 === 0;
    const seq = down ? layers.slice(1) : layers.slice(0, -1).reverse();
    for (const layer of seq) {
      for (const n of layer) {
        const nbrIds = down ? (dagIn.get(n.id) || []) : (dagOut.get(n.id) || []);
        n.bary = nbrIds.length ? d3.mean(nbrIds, id => byId.get(id).pos) : n.pos;
      }
      layer.sort((a, b) => a.bary - b.bary);
      layer.forEach((n, idx) => { n.pos = idx; });
    }
  }

  // 4. Node card dimensions and coordinates
  for (const n of nodes) {
    if (n.type === "task" || n.type === "output") {
      n.w = 98; n.h = 42;
    } else if (n.type === "op") {
      n.w = 172; n.h = 48;
    } else {
      n.w = 212; n.h = 72;
    }
  }

  const padX = 36, padY = 46;
  const colGap = direction === "LR" ? 66 : 52;
  const rowGap = direction === "LR" ? 24 : 32;

  let totalW, totalH;
  if (direction === "LR") {
    const lWidths = layers.map(l => d3.max(l, n => n.w) || 120);
    const lHeights = layers.map(l => d3.sum(l, n => n.h) + rowGap * Math.max(0, l.length - 1));
    const innerH = Math.max(100, d3.max(lHeights) || 100);
    let cx = padX;
    layers.forEach((layer, li) => {
      const lw = lWidths[li], lh = lHeights[li];
      let cy = padY + (innerH - lh) / 2;
      for (const n of layer) {
        n.x = cx + (lw - n.w) / 2;
        n.y = cy;
        cy += n.h + rowGap;
      }
      cx += lw + colGap;
    });
    totalW = cx - colGap + padX;
    totalH = innerH + 2 * padY + 32;
  } else {
    const lHeights = layers.map(l => d3.max(l, n => n.h) || 56);
    const lWidths = layers.map(l => d3.sum(l, n => n.w) + rowGap * Math.max(0, l.length - 1));
    const innerW = Math.max(220, d3.max(lWidths) || 220);
    let cy = padY;
    layers.forEach((layer, li) => {
      const lh = lHeights[li], lw = lWidths[li];
      let cx = padX + (innerW - lw) / 2;
      for (const n of layer) {
        n.x = cx;
        n.y = cy + (lh - n.h) / 2;
        cx += n.w + rowGap;
      }
      cy += lh + colGap;
    });
    totalW = innerW + 2 * padX + 36;
    totalH = cy - colGap + padY;
  }

  const edges = rawEdges.map(e => {
    const s = byId.get(e.source);
    const t = byId.get(e.target);
    const selfLoop = s.id === t.id;
    const back = selfLoop || backSet.has(`${s.id}-->${t.id}`) || t.rank <= s.rank;
    let path;
    if (selfLoop) {
      const cx = s.x + s.w / 2, top = s.y;
      path = `M${cx - 22},${top} C${cx - 40},${top - 38} ${cx + 40},${top - 38} ${cx + 22},${top}`;
    } else if (direction === "LR") {
      if (back) {
        const x1 = s.x + s.w / 2, y1 = s.y + s.h;
        const x2 = t.x + t.w / 2, y2 = t.y + t.h;
        const dip = Math.max(y1, y2) + 34 + Math.abs(x1 - x2) * 0.1;
        path = `M${x1},${y1} C${x1},${dip} ${x2},${dip} ${x2},${y2}`;
      } else {
        const sx = s.x + s.w, sy = s.y + s.h / 2;
        const tx = t.x, ty = t.y + t.h / 2;
        const mx = (sx + tx) / 2;
        path = `M${sx},${sy} C${mx},${sy} ${mx},${ty} ${tx},${ty}`;
      }
    } else {
      if (back) {
        const x1 = s.x + s.w, y1 = s.y + s.h / 2;
        const x2 = t.x + t.w, y2 = t.y + t.h / 2;
        const rx = Math.max(x1, x2) + 38 + Math.abs(y1 - y2) * 0.1;
        path = `M${x1},${y1} C${rx},${y1} ${rx},${y2} ${x2},${y2}`;
      } else {
        const sx = s.x + s.w / 2, sy = s.y + s.h;
        const tx = t.x + t.w / 2, ty = t.y;
        const my = (sy + ty) / 2;
        path = `M${sx},${sy} C${sx},${my} ${tx},${my} ${tx},${ty}`;
      }
    }
    return Object.assign({}, e, { s, t, selfLoop, back, path });
  });

  return { nodes, edges, width: totalW, height: totalH, direction };
}

function renderD3Architecture(container, design, opts = {}) {
  const host = d3.select(container);
  host.selectAll("*").remove();

  const hasRuntime = runtimeGraphsByDesign.has(design.id);
  const graph = getGraph(design, opts.preferRuntime ?? S.useRuntime);
  if (!graph || graph.error || !graph.nodes || !graph.nodes.length) {
    host.append("div")
      .attr("class", "card")
      .style("margin", "0")
      .html(`<span class="muted">${esc((graph && graph.error) || "No architecture diagram available for this design.")}</span>`);
    return;
  }

  const uid = ++archInstanceSeq;
  const compact = Boolean(opts.compact);

  const wrap = host.append("div").attr("class", "arch-wrap");
  const preMeasuredW = Math.floor(wrap.node().getBoundingClientRect().width || (compact ? 520 : 720));
  const rawDir = opts.direction || S.direction || "auto";
  const direction = rawDir === "auto" ? (preMeasuredW < 520 ? "TB" : "LR") : rawDir;
  const L = layoutDesignGraph(graph, direction);

  // Toolbar
  const toolbar = wrap.append("div").attr("class", "arch-toolbar");
  const legend = toolbar.append("div").attr("class", "arch-legend");
  legend.html(`
    <span><i class="edge-sample"></i> data flow</span>
    <span><i class="edge-sample ctl"></i> routing / control</span>
    <span><i class="edge-sample back"></i> loop / feedback</span>
    ${graph.runtime ? `<span class="mini-tag win">Runtime call log</span>` : `<span class="mini-tag">Static AST</span>`}
  `);

  const actions = toolbar.append("div").attr("class", "row");
  if (hasRuntime && !compact) {
    const rtBtn = actions.append("button")
      .attr("class", "btn sm" + ((opts.preferRuntime ?? S.useRuntime) ? " active" : ""))
      .text((opts.preferRuntime ?? S.useRuntime) ? "Runtime Trace" : "Switch to Runtime")
      .on("click", () => {
        S.useRuntime = !S.useRuntime;
        rerender();
      });
    rtBtn.attr("title", "Toggle between static AST dataflow and runtime call_log.jsonl graph");
  }

  let fitFn = null;
  let animateFlowFn = null;
  let svgRef = null;

  if (!compact) {
    const dirBtn = actions.append("button")
      .attr("class", "btn sm")
      .text(direction === "LR" ? "Layout: Left → Right" : "Layout: Top → Bottom")
      .on("click", () => {
        S.direction = direction === "LR" ? "TB" : "LR";
        rerender();
      });
    dirBtn.attr("title", "Toggle horizontal or vertical layered DAG layout");
  }

  actions.append("button")
    .attr("class", "btn sm")
    .text("▶ Animate Flow")
    .on("click", () => { if (animateFlowFn) animateFlowFn(); });

  actions.append("button")
    .attr("class", "btn sm")
    .text("Fit")
    .on("click", () => { if (fitFn) fitFn(true); });

  actions.append("button")
    .attr("class", "btn sm")
    .text("SVG ↓")
    .on("click", () => {
      if (svgRef) {
        const slug = String(design.name || design.id).toLowerCase().replace(/[^a-z0-9]+/g, "-");
        exportSvgElement(svgRef.node(), `${slug || "design"}-architecture.svg`);
      }
    });

  const svgHost = wrap.append("div").attr("class", "arch-svg-host");
  const measuredW = Math.floor(wrap.node().getBoundingClientRect().width || svgHost.node().clientWidth || preMeasuredW);
  const boxW = Math.max(260, measuredW);
  const minH = compact ? 210 : 240;
  const maxH = compact ? 420 : 540;
  const estScale = Math.min(1.02, (boxW - 32) / Math.max(L.width, 1));
  const boxH = Math.max(minH, Math.min(maxH, Math.round(L.height * estScale + 36)));
  svgHost.style("min-height", boxH + "px");

  const svg = svgHost.append("svg")
    .attr("width", boxW)
    .attr("height", boxH)
    .attr("viewBox", `0 0 ${boxW} ${boxH}`);
  svgRef = svg;

  const isDark = document.documentElement.getAttribute("data-theme") === "dark";
  const C = isDark ? {
    data: "#94a3b8", ctl: "#a78bfa", back: "#fbbf24",
    taskFill: "#1e293b", taskStroke: "#94a3b8",
    outFill: "#064e3b", outStroke: "#34d399",
    opFill: "#2e1065", opStroke: "#a78bfa",
    agFill: "#172554", agStroke: "#60a5fa",
    agPanelFill: "#1e1b4b", agPanelStroke: "#818cf8",
    agWarnFill: "#451a03", agWarnStroke: "#fbbf24",
    ink: "#f8fafc", sub: "#94a3b8", badgeInk: "#93c5fd",
  } : {
    data: "#64748b", ctl: "#7c3aed", back: "#d97706",
    taskFill: "#f1f5f9", taskStroke: "#64748b",
    outFill: "#ecfdf5", outStroke: "#059669",
    opFill: "#f5f3ff", opStroke: "#7c3aed",
    agFill: "#eff6ff", agStroke: "#2563eb",
    agPanelFill: "#eef2ff", agPanelStroke: "#4f46e5",
    agWarnFill: "#fffbeb", agWarnStroke: "#d97706",
    ink: "#0f172a", sub: "#64748b", badgeInk: "#1d4ed8",
  };

  const defs = svg.append("defs");
  [
    ["data", C.data],
    ["ctl", C.ctl],
    ["back", C.back],
  ].forEach(([key, col]) => {
    defs.append("marker")
      .attr("id", `arr-${key}-${uid}`)
      .attr("viewBox", "0 0 10 10")
      .attr("refX", 9)
      .attr("refY", 5)
      .attr("markerWidth", 8)
      .attr("markerHeight", 8)
      .attr("orient", "auto")
      .append("path")
      .attr("d", "M0,1 L10,5 L0,9 z")
      .attr("fill", col);
  });

  const rootG = svg.append("g");
  const zoom = d3.zoom()
    .scaleExtent([0.25, 3.2])
    .on("zoom", ev => rootG.attr("transform", ev.transform));
  svg.call(zoom);

  fitFn = (animate = false) => {
    const pad = 18;
    const scale = Math.max(0.22, Math.min(1.05, (boxW - 2 * pad) / Math.max(L.width, 1), (boxH - 2 * pad) / Math.max(L.height, 1)));
    const tx = (boxW - L.width * scale) / 2;
    const ty = (boxH - L.height * scale) / 2;
    const transform = d3.zoomIdentity.translate(tx, ty).scale(scale);
    if (animate) svg.transition().duration(320).call(zoom.transform, transform);
    else svg.call(zoom.transform, transform);
  };
  fitFn(false);

  const edgeStroke = e => e.kind === "control" ? C.ctl : e.back ? C.back : C.data;
  const edgeMarker = e => `url(#arr-${e.kind === "control" ? "ctl" : e.back ? "back" : "data"}-${uid})`;

  const edgeG = rootG.append("g");
  const particleG = rootG.append("g").style("pointer-events", "none");
  const nodeG = rootG.append("g");

  const edgeSel = edgeG.selectAll("path")
    .data(L.edges)
    .join("path")
    .attr("class", "arch-edge")
    .attr("d", e => e.path)
    .attr("stroke", edgeStroke)
    .attr("stroke-width", e => e.weight ? Math.min(4.2, 1.3 + Math.sqrt(e.weight) * 0.7) : 1.85)
    .attr("stroke-dasharray", e => e.kind === "control" ? "4 3" : e.back ? "6 3" : null)
    .attr("marker-end", edgeMarker)
    .attr("opacity", 0.86)
    .on("mouseenter", (ev, e) => {
      const kindDesc = e.selfLoop
        ? "Iterative self-refinement / multi-round debate"
        : e.kind === "control"
          ? "Control / routing decision"
          : e.back
            ? "Feedback loop to upstream role"
            : "Dataflow (Info passed in input_infos)";
      const wt = e.weight != null ? `<br><span class="muted">${e.weight} flows / question</span>` : "";
      showTip(ev, `<b>${esc(e.s.label)} → ${esc(e.t.label)}</b><br>${kindDesc}${wt}`);
    })
    .on("mousemove", moveTip)
    .on("mouseleave", hideTip);

  const nodeSel = nodeG.selectAll("g.arch-node")
    .data(L.nodes, n => n.id)
    .join("g")
    .attr("class", n => "arch-node" + (S.selectedNodeId === n.id ? " active" : ""))
    .attr("transform", n => `translate(${n.x},${n.y})`)
    .on("mouseenter", (ev, n) => {
      const connectedNodes = new Set([n.id]);
      edgeSel.classed("hl", e => {
        const hit = e.source === n.id || e.target === n.id;
        if (hit) { connectedNodes.add(e.source); connectedNodes.add(e.target); }
        return hit;
      }).classed("dim", e => e.source !== n.id && e.target !== n.id);
      nodeSel.classed("dim", m => !connectedNodes.has(m.id));

      const lines = [];
      lines.push(`<b>${esc(n.label)}</b>`);
      if (n.type === "agent") {
        if (n.fields && n.fields.length) lines.push(`Output fields: <code>${esc(n.fields.join(" → "))}</code>`);
        if (n.instances != null) lines.push(`Instances: <b>${n.instances}</b> · Call sites: <b>${n.callSites}</b>`);
        if (n.role) lines.push(`Role: ${esc(trunc(n.role, 110))}`);
        if (n.answerFirst) lines.push(`<span style="color:#fbbf24">⚠ Answer requested before reasoning field</span>`);
      } else if (n.type === "op") {
        lines.push("Plain Python aggregation or execution step inside forward()");
      }
      lines.push(`<span style="color:#94a3b8">Click to inspect prompt &amp; highlight code</span>`);
      showTip(ev, lines.join("<br>"));
    })
    .on("mousemove", moveTip)
    .on("mouseleave", () => {
      hideTip();
      edgeSel.classed("hl", false).classed("dim", false);
      nodeSel.classed("dim", false);
    })
    .on("click", (ev, n) => {
      ev.stopPropagation();
      S.selectedNodeId = n.id;
      nodeSel.classed("active", m => m.id === n.id);
      if (opts.onSelectNode) opts.onSelectNode(n);
    });

  svg.on("click", () => {
    S.selectedNodeId = null;
    nodeSel.classed("active", false);
    if (opts.onSelectNode) opts.onSelectNode(null);
  });

  nodeSel.each(function (n) {
    const g = d3.select(this);
    if (n.type === "task" || n.type === "output") {
      const isTask = n.type === "task";
      g.append("rect")
        .attr("class", "card-rect")
        .attr("width", n.w)
        .attr("height", n.h)
        .attr("rx", 21)
        .attr("fill", isTask ? C.taskFill : C.outFill)
        .attr("stroke", isTask ? C.taskStroke : C.outStroke)
        .attr("stroke-width", 1.7);
      g.append("text")
        .attr("x", n.w / 2)
        .attr("y", n.h / 2 + 4)
        .attr("text-anchor", "middle")
        .attr("font-size", 12)
        .attr("font-weight", 650)
        .style("fill", C.ink)
        .text(n.label);
      return;
    }

    if (n.type === "op") {
      g.append("rect")
        .attr("class", "card-rect")
        .attr("width", n.w)
        .attr("height", n.h)
        .attr("rx", 9)
        .attr("fill", C.opFill)
        .attr("stroke", C.opStroke)
        .attr("stroke-width", 1.6)
        .attr("stroke-dasharray", "4 2");
      g.append("text")
        .attr("x", n.w / 2)
        .attr("y", n.h / 2 + 4)
        .attr("text-anchor", "middle")
        .attr("font-size", 11.5)
        .attr("font-weight", 600)
        .style("fill", C.ink)
        .text(trunc(n.label, 24));
      return;
    }

    // LLMAgentBase role card
    const warn = n.answerFirst === true;
    const isPanel = (n.members || 1) > 1;
    const fill = warn ? C.agWarnFill : isPanel ? C.agPanelFill : C.agFill;
    const stroke = warn ? C.agWarnStroke : isPanel ? C.agPanelStroke : C.agStroke;

    g.append("rect")
      .attr("class", "card-rect")
      .attr("width", n.w)
      .attr("height", n.h)
      .attr("rx", 10)
      .attr("fill", fill)
      .attr("stroke", stroke)
      .attr("stroke-width", 1.7);

    // Multiplicity badge in top-right corner
    const mult = (typeof n.instances === "number" && n.instances > 1)
      ? `×${n.instances}`
      : (n.instances == null && n.inLoop ? "×N" : "");
    const titleMax = mult ? 21 : 26;

    g.append("text")
      .attr("x", 11)
      .attr("y", 21)
      .attr("font-size", 12)
      .attr("font-weight", 650)
      .style("fill", C.ink)
      .text(trunc(n.label, titleMax));

    if (mult) {
      const pillW = Math.max(26, mult.length * 7 + 10);
      g.append("rect")
        .attr("x", n.w - pillW - 8)
        .attr("y", 7)
        .attr("width", pillW)
        .attr("height", 17)
        .attr("rx", 8.5)
        .attr("fill", stroke)
        .attr("opacity", 0.18);
      g.append("text")
        .attr("x", n.w - pillW / 2 - 8)
        .attr("y", 19)
        .attr("text-anchor", "middle")
        .attr("font-size", 10.5)
        .attr("font-weight", 700)
        .style("fill", stroke)
        .text(mult);
    }

    // Output fields row
    const fieldStr = (n.fields && n.fields.length) ? n.fields.join(" → ") : "?";
    g.append("text")
      .attr("x", 11)
      .attr("y", 40)
      .attr("font-family", "var(--mono)")
      .attr("font-size", 10.5)
      .style("fill", C.sub)
      .text("[" + trunc(fieldStr, 27) + "]");

    // Traits / temperature / loop / routing badges row
    const tags = [];
    if (isPanel) tags.push(`${n.members} roles`);
    if (typeof n.temperature === "number") tags.push(`T=${n.temperature}`);
    else if (Array.isArray(n.temperature) && n.temperature.length) tags.push(`T=${n.temperature[0]}..`);
    if (n.callsPerQ != null) tags.push(`${n.callsPerQ} calls/q`);
    if (n.inLoop) tags.push("↻ loop");
    if (n.routed) tags.push("⑂ routed");
    else if (n.conditional) tags.push("? cond");
    if (warn) tags.push("⚠ ans-first");

    g.append("text")
      .attr("x", 11)
      .attr("y", 58)
      .attr("font-size", 10)
      .attr("font-weight", 550)
      .style("fill", warn ? C.agWarnStroke : C.badgeInk)
      .text(trunc(tags.join(" · ") || "LLMAgentBase", 32));
  });

  // Animated dataflow pulse along edges rank-by-rank
  let activeTimer = null;
  animateFlowFn = () => {
    if (activeTimer) { activeTimer.stop(); activeTimer = null; }
    particleG.selectAll("*").remove();

    const items = [];
    edgeSel.each(function (e) {
      let totalLen = 0;
      try { totalLen = this.getTotalLength(); } catch (_) { totalLen = 0; }
      if (totalLen < 4) return;
      const delay = (e.s.rank || 0) * 320 + (e.back ? 240 : 0);
      const col = e.kind === "control" ? C.ctl : e.back ? C.back : "#3b82f6";
      const dot = particleG.append("circle")
        .attr("r", 4.6)
        .attr("fill", col)
        .attr("stroke", "#ffffff")
        .attr("stroke-width", 1.2)
        .attr("opacity", 0);
      items.push({ pathNode: this, totalLen, delay, dur: 620, dot });
    });

    const maxTime = d3.max(items, it => it.delay + it.dur) || 1000;
    activeTimer = d3.timer(elapsed => {
      for (const it of items) {
        const local = elapsed - it.delay;
        if (local < 0 || local > it.dur) {
          it.dot.attr("opacity", 0);
        } else {
          const t = local / it.dur;
          const pt = it.pathNode.getPointAtLength(t * it.totalLen);
          it.dot.attr("cx", pt.x).attr("cy", pt.y).attr("opacity", 0.95);
        }
      }
      if (elapsed > maxTime + 60) {
        particleG.selectAll("*").remove();
        activeTimer.stop();
        activeTimer = null;
      }
    });
  };
}
