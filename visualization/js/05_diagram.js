// ---- Design diagrams: layered left-to-right dataflow -------------------------------
const TRAITS = [
  ["parallel", "Parallel copies", "Two or more copies of one worker agent (sampling, panels, debate members)."],
  ["iterative", "Self-loop", "An agent reads its own earlier output: refinement or debate rounds."],
  ["routing", "Routing / gating", "Which agent runs, or whether it runs, depends on another worker's output."],
  ["vote", "Python rank / vote", "Plain Python chooses among worker outputs (Counter, majority, max/sorted with a key)."],
  ["exec", "Runs worker code", "Code written by a worker is executed (ARC transform functions, eval)."],
  ["directTask", "Worker-free path", "Some return path answers from the task without any worker call (designer-written solver or fallback)."],
  ["answerFirst", "Answer-first fields", "No worker agent lists a reasoning field before its answer field."],
];
const TRAIT_LABEL = Object.fromEntries(TRAITS.map(t => [t[0], t[1]]));

function drawDiagram(host, graph, options = {}) {
  const compact = !!options.compact;
  clear(host);
  host.classList.add("diagram");
  host.classList.toggle("compact", compact);
  if (!graph || graph.error) { host.append(el("p", graph?.error || "No diagram available.", "empty")); return; }
  const nodes = graph.nodes.map(n => ({...n}));
  const byId = new Map(nodes.map(n => [n.id, n]));
  const edges = graph.edges.filter(e => byId.has(e.source) && byId.has(e.target));
  const out = new Map(nodes.map(n => [n.id, []]));
  edges.forEach(e => { if (e.source !== e.target) out.get(e.source).push(e.target); });
  // Back edges from a DFS rooted at the task make the remaining graph acyclic.
  const mark = new Map(), back = new Set();
  const visit = u => {
    mark.set(u, 1);
    for (const v of out.get(u)) {
      if (mark.get(v) === 1) back.add(`${u}>${v}`);
      else if (!mark.get(v)) visit(v);
    }
    mark.set(u, 2);
  };
  if (byId.has("task")) visit("task");
  nodes.forEach(n => { if (!mark.get(n.id)) visit(n.id); });
  const forward = edges.filter(e => e.source !== e.target && !back.has(`${e.source}>${e.target}`));
  const rank = new Map(nodes.map(n => [n.id, 0]));
  const indegree = new Map(nodes.map(n => [n.id, 0]));
  forward.forEach(e => indegree.set(e.target, indegree.get(e.target) + 1));
  const queue = nodes.filter(n => indegree.get(n.id) === 0).map(n => n.id);
  while (queue.length) {
    const u = queue.shift();
    forward.filter(e => e.source === u).forEach(e => {
      rank.set(e.target, Math.max(rank.get(e.target), rank.get(u) + 1));
      indegree.set(e.target, indegree.get(e.target) - 1);
      if (indegree.get(e.target) === 0) queue.push(e.target);
    });
  }
  const maxRank = d3.max(nodes.filter(n => n.id !== "output"), n => rank.get(n.id)) || 0;
  if (byId.has("output")) rank.set("output", maxRank + 1);
  if (byId.has("task")) rank.set("task", 0);
  nodes.forEach(n => { if (n.id !== "task" && rank.get(n.id) === 0) rank.set(n.id, 1); });
  const layers = d3.groups(nodes, n => rank.get(n.id)).sort((a, b) => a[0] - b[0]).map(([, list]) => list);
  // Barycentric ordering within layers.
  const position = new Map();
  layers.forEach(layer => layer.forEach((n, i) => position.set(n.id, i)));
  for (let pass = 0; pass < 4; pass++) {
    layers.forEach((layer, index) => {
      if (index === 0) return;
      layer.forEach(n => {
        const preds = forward.filter(e => e.target === n.id).map(e => position.get(e.source));
        n.bary = preds.length ? d3.mean(preds) : position.get(n.id);
      });
      layer.sort((a, b) => a.bary - b.bary);
      layer.forEach((n, i) => position.set(n.id, i));
    });
  }
  const nodeW = compact ? 112 : 172;
  const heightOf = n => n.type === "agent" ? (compact ? 34 : 54) : n.type === "op" ? (compact ? 28 : 36) : (compact ? 24 : 30);
  const widthOf = n => n.type === "agent" || n.type === "op" ? nodeW : (compact ? 64 : 84);
  const narrow = !compact && (host.clientWidth || 999) < 520 && layers.length > 2;
  const vertical = options.orientation === "vertical" || (options.orientation !== "horizontal" && (narrow || layers.length > (compact ? 4 : 5)));
  const hasBack = forward.length + edges.filter(e => e.source === e.target).length !== edges.length;
  const loopRoom = compact ? 14 : 22, backRoom = hasBack ? (compact ? 18 : 34) : 0;
  let width, height;
  if (!vertical) {
    const colGap = compact ? 30 : 58, rowGap = compact ? 10 : 18;
    const layerHeights = layers.map(layer => d3.sum(layer, heightOf) + rowGap * (layer.length - 1));
    const innerH = Math.max(...layerHeights, 40);
    let cursor = 4;
    layers.forEach((layer, index) => {
      const colW = d3.max(layer, widthOf);
      let y = loopRoom + (innerH - layerHeights[index]) / 2;
      layer.forEach(n => { n.w = widthOf(n); n.h = heightOf(n); n.x = cursor + (colW - n.w) / 2; n.y = y; y += n.h + rowGap; });
      cursor += colW + colGap;
    });
    width = cursor - colGap + 8;
    height = innerH + loopRoom + backRoom + 12;
  } else {
    const rowGap = compact ? 22 : 40, colGap = compact ? 12 : 22;
    const layerWidths = layers.map(layer => d3.sum(layer, widthOf) + colGap * (layer.length - 1));
    const innerW = Math.max(...layerWidths, 120);
    let cursor = 6;
    layers.forEach((layer, index) => {
      const rowH = d3.max(layer, heightOf);
      let x = 6 + (innerW - layerWidths[index]) / 2;
      layer.forEach(n => { n.w = widthOf(n); n.h = heightOf(n); n.x = x; n.y = cursor + (rowH - n.h) / 2; x += n.w + colGap; });
      cursor += rowH + rowGap;
    });
    width = innerW + 12 + loopRoom + backRoom;
    height = cursor - rowGap + 8;
  }
  const id = `dg${++uid}`;
  const available = Math.max(160, host.clientWidth || options.width || width);
  const scale = Math.min(1, available / width, options.maxHeight ? options.maxHeight / height : 1);
  const svg = d3.select(host).append("svg").attr("width", Math.round(width * scale)).attr("height", Math.round(height * scale))
    .attr("viewBox", `0 0 ${width} ${height}`).attr("role", "img")
    .attr("aria-label", options.label || `Design diagram with ${nodes.filter(n => n.type === "agent").length} worker roles`);
  const defs = svg.append("defs");
  [["arrow", ""], ["arrow-accent", "accent"]].forEach(([name, cls]) => {
    defs.append("marker").attr("id", `${id}-${name}`).attr("class", cls).attr("viewBox", "0 0 8 8").attr("refX", 7).attr("refY", 4)
      .attr("markerWidth", 7).attr("markerHeight", 7).attr("orient", "auto-start-reverse").append("path").attr("d", "M0,0L8,4L0,8Z");
  });
  const edgeLayer = svg.append("g");
  const right = d3.max(nodes, n => n.x + n.w), bottom = d3.max(nodes, n => n.y + n.h);
  edges.forEach(e => {
    const s = byId.get(e.source), t = byId.get(e.target);
    let path, cls = `edge ${e.kind === "control" ? "control" : ""}`;
    const direct = e.source === "task" && e.target === "output";
    if (direct) cls = "edge direct";
    const isBack = back.has(`${e.source}>${e.target}`);
    if (s === t) {
      cls = "edge loop";
      if (!vertical) {
        const cx = s.x + s.w - (compact ? 18 : 26), top = s.y;
        path = `M${cx - 8},${top} C${cx - 14},${top - loopRoom + 2} ${cx + 14},${top - loopRoom + 2} ${cx + 8},${top}`;
      } else {
        const cy = s.y + s.h / 2, side = s.x + s.w;
        path = `M${side},${cy - 8} C${side + loopRoom},${cy - 14} ${side + loopRoom},${cy + 14} ${side},${cy + 8}`;
      }
    } else if (isBack) {
      cls += " back";
      if (!vertical) {
        const sx = s.x + s.w / 2, tx = t.x + t.w / 2, base = bottom + backRoom - 4;
        path = `M${sx},${s.y + s.h} C${sx},${base} ${tx},${base} ${tx},${t.y + t.h}`;
      } else {
        const sy = s.y + s.h / 2, ty = t.y + t.h / 2, side = right + loopRoom + backRoom - 4;
        path = `M${s.x + s.w},${sy} C${side},${sy} ${side},${ty} ${t.x + t.w},${ty}`;
      }
    } else if (!vertical) {
      const sx = s.x + s.w, sy = s.y + s.h / 2, tx = t.x, ty = t.y + t.h / 2, mid = (sx + tx) / 2;
      path = `M${sx},${sy} C${mid},${sy} ${mid},${ty} ${tx - 2},${ty}`;
    } else {
      const sx = s.x + s.w / 2, sy = s.y + s.h, tx = t.x + t.w / 2, ty = t.y, mid = (sy + ty) / 2;
      path = `M${sx},${sy} C${sx},${mid} ${tx},${mid} ${tx},${ty - 2}`;
    }
    edgeLayer.append("path").attr("d", path).attr("class", cls)
      .attr("marker-end", `url(#${id}-${cls.includes("loop") || direct ? "arrow-accent" : "arrow"})`);
    if (direct && !compact) {
      const mx = vertical ? (s.x + s.w / 2 + t.x + t.w / 2) / 2 + 6 : (s.x + s.w + t.x) / 2;
      const my = vertical ? (s.y + s.h + t.y) / 2 : Math.min(s.y, t.y) - 4;
      text(edgeLayer, mx, my, "no worker call", "muted-label accent-label", vertical ? "start" : "middle");
    }
  });
  const nodeLayer = svg.append("g");
  nodes.forEach(n => {
    const cls = n.type === "agent" ? `node-agent${n.routed ? " routed" : ""}${n.answerFirst ? " af" : ""}` : n.type === "op" ? "node-op" : "node-io";
    const g = nodeLayer.append("g").attr("class", cls).attr("transform", `translate(${n.x},${n.y})`).datum(n);
    g.append("rect").attr("width", n.w).attr("height", n.h).attr("rx", n.type === "agent" ? 8 : n.type === "op" ? 4 : n.h / 2);
    if (n.type === "agent") {
      const maxChars = Math.floor((n.w - 16) / (compact ? 5.4 : 6.1));
      const lines = wrapLines(n.label, maxChars, compact ? 2 : 2);
      lines.forEach((line, i) => text(g, 8, (compact ? 13 : 16) + i * (compact ? 11 : 13), line, "node-label"));
      if (!compact) {
        const marks = [n.inLoop ? "loop" : null, n.conditional ? "if" : null, n.routed ? "routed" : null].filter(Boolean).join(" · ");
        const fieldText = n.fields.length ? `→ ${n.fields.join(", ")}` : "";
        text(g, 8, n.h - 7, [fieldText, marks].filter(Boolean).join("  ").slice(0, Math.floor((n.w - 12) / 5)), "node-sub");
      }
      const count = n.instances == null ? (n.inLoop ? "×n" : null) : n.instances > 1 ? `×${n.instances}` : null;
      if (count) {
        const badge = g.append("g").attr("class", "badge").attr("transform", `translate(${n.w - (compact ? 22 : 26)},${-7})`);
        badge.append("rect").attr("width", compact ? 22 : 26).attr("height", 14).attr("rx", 7);
        badge.append("text").attr("x", compact ? 11 : 13).attr("y", 10.5).attr("text-anchor", "middle").text(count);
      }
    } else {
      const maxChars = Math.floor((n.w - 10) / (compact ? 5.2 : 6));
      text(g, n.w / 2, n.h / 2 + 4, wrapLines(n.label, maxChars, 1)[0], "node-label", "middle");
    }
    interactive(g, d => {
      if (d.type !== "agent") return `${d.label}${d.type === "op" ? "\nPlain Python inside the design" : ""}`;
      return [`${d.label}${d.members > 1 ? ` (${d.members} roles built together)` : ""}`,
        d.fields.length ? `Output fields: ${d.fields.join(", ")}` : null,
        d.role ? `Role: ${d.role.length > 120 ? d.role.slice(0, 118) + "…" : d.role}` : null,
        d.temperature != null ? `Temperature: ${Array.isArray(d.temperature) ? d.temperature.join(" / ") : d.temperature}` : null,
        `Copies built: ${d.instances ?? "depends on input"} · call sites: ${d.callSites}`,
        [d.inLoop ? "called in a loop" : null, d.conditional ? "conditional" : null, d.routed ? "chosen by another worker's output" : null,
          d.answerFirst ? "answer field before any reasoning field" : null].filter(Boolean).join(" · ") || null]
        .filter(Boolean).join("\n");
    });
  });
}
function traitApplies(key, experiment) {
  // Answer-field order is only meaningful where agents return an answer field, not ARC grids.
  return !(key === "answerFirst" && (experiment === "arc" || experiment === "original-arc"));
}
function traitChips(flags, container, experiment) {
  const chips = el("div", null, "chips");
  TRAITS.forEach(([key, label]) => {
    if (flags?.[key] && traitApplies(key, experiment)) chips.append(el("span", label, `chip on${key === "answerFirst" || key === "directTask" ? " bad" : ""}`));
  });
  if (flags?.roles != null) chips.append(el("span", `${flags.roles} worker role${flags.roles === 1 ? "" : "s"}`, "chip"));
  if (flags?.statements != null) chips.append(el("span", `${flags.statements} statements`, "chip"));
  container.append(chips);
  return chips;
}
