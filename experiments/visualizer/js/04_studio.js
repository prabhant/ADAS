/* 04_studio.js — Tab 01: Interactive Architecture Studio & Side-by-Side Comparator. */

const STUDIO_FILTERS = [
  { id: "all", label: "All" },
  { id: "winners", label: "★ Winners" },
  { id: "seeds", label: "Seeds" },
  { id: "parallel", label: "Parallel" },
  { id: "iterative", label: "Iterative" },
  { id: "routing", label: "Routed" },
  { id: "vote", label: "Vote" },
  { id: "exec", label: "Code Exec" },
  { id: "answerFirst", label: "⚠ Ans-First" },
];

function filteredStudioDesigns() {
  const base = S.studioAllExps ? ATLAS.designs : visibleDesignsInExp(S.experiment);
  const q = S.studioQuery.trim().toLowerCase();
  const list = base.filter(d => {
    if (!S.studioAllExps && S.studioCell !== "all" && d.cell !== S.studioCell) return false;
    const f = S.studioFilter;
    if (f === "winners" && !d.selected) return false;
    if (f === "seeds" && !d.seed) return false;
    if (["parallel", "iterative", "routing", "vote", "exec", "answerFirst"].includes(f)) {
      if (!(d.flags && d.flags[f])) return false;
    }
    if (q) {
      const hay = `${d.name || ""} ${d.id} ${d.cell} ${d.designer} ${(d.motifs || []).join(" ")}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });

  const sorted = [...list];
  if (S.studioSort === "test") {
    sorted.sort((a, b) => (b.test ?? -1) - (a.test ?? -1));
  } else if (S.studioSort === "val") {
    sorted.sort((a, b) => (b.validation ?? -1) - (a.validation ?? -1));
  } else if (S.studioSort === "calls") {
    sorted.sort((a, b) => (b.calls ?? -1) - (a.calls ?? -1));
  } else if (S.studioSort === "stmts") {
    sorted.sort((a, b) => ((b.flags && b.flags.statements) || 0) - ((a.flags && a.flags.statements) || 0));
  } else {
    sorted.sort((a, b) => {
      if (a.cell !== b.cell) return String(a.cell).localeCompare(String(b.cell));
      const ga = a.seed ? -1 : Number(a.generation || 0);
      const gb = b.seed ? -1 : Number(b.generation || 0);
      return ga - gb;
    });
  }
  return sorted;
}

function renderNodeInspector(container, node, onJumpLines) {
  if (!node) {
    container.innerHTML = `<span class="muted">Click any node in the D3 architecture diagram above to inspect its role persona, extracted prompt instructions, specialist members, and corresponding Python lines.</span>`;
    return;
  }
  const lines = [...(node.lines || []), ...(node.callLines || [])];
  const lineBadges = lines.length
    ? `<button class="btn sm" id="ni-jump-btn">Jump to line${lines.length > 1 ? "s" : ""} ${lines.slice(0, 5).join(", ")}</button>`
    : "";

  let html = `<div class="row" style="justify-content:space-between">
    <div><b>${esc(node.label)}</b> <span class="mini-tag">${esc(node.type)}</span></div>
    ${lineBadges}
  </div>`;

  if (node.type === "agent") {
    const meta = [];
    if (node.fields && node.fields.length) meta.push(`Fields: <code>${esc(node.fields.join(" → "))}</code>`);
    if (node.instances != null) meta.push(`Instances: <b>${node.instances}</b>`);
    if (node.callSites != null) meta.push(`Call sites: <b>${node.callSites}</b>`);
    if (node.temperature != null) meta.push(`Temp: <b>${Array.isArray(node.temperature) ? node.temperature.join(", ") : node.temperature}</b>`);
    html += `<div class="small muted" style="margin-top:4px">${meta.join(" · ")}</div>`;

    if (node.role && node.role !== "varies") {
      html += `<div style="margin-top:6px"><span class="muted small">Role persona:</span> ${esc(node.role)}</div>`;
    }
    if (node.memberDetails && node.memberDetails.length) {
      html += `<div style="margin-top:6px"><span class="muted small">Grouped specialist panel (${node.memberDetails.length}):</span><ul style="margin:4px 0 0 18px;padding:0">`;
      for (const m of node.memberDetails) {
        html += `<li class="small"><b>${esc(m.label)}</b>${m.temperature != null ? ` (T=${m.temperature})` : ""}${m.role ? ` — ${esc(m.role)}` : ""}</li>`;
      }
      html += `</ul></div>`;
    }
    if (node.instructions && node.instructions.length) {
      html += `<div style="margin-top:6px" class="muted small">Extracted call-site instruction prompt${node.instructions.length > 1 ? "s" : ""}:</div>`;
      for (const inst of node.instructions) {
        html += `<div class="ni-prompt">${esc(inst)}</div>`;
      }
    }
  } else if (node.type === "op") {
    html += `<div class="small muted" style="margin-top:4px">Deterministic Python aggregation / execution step operating over worker outputs inside <code>forward()</code>.</div>`;
  } else if (node.type === "task") {
    html += `<div class="small muted" style="margin-top:4px">Input <code>taskInfo</code> passed into <code>forward(self, taskInfo)</code>.</div>`;
  } else if (node.type === "output") {
    html += `<div class="small muted" style="margin-top:4px">Final returned answer from <code>forward(self, taskInfo)</code>.</div>`;
  }

  container.innerHTML = html;
  const jumpBtn = container.querySelector("#ni-jump-btn");
  if (jumpBtn && onJumpLines) {
    jumpBtn.addEventListener("click", () => onJumpLines(lines));
  }
}

function renderStudio(root) {
  const list = filteredStudioDesigns();
  let current = designById.get(S.selected);
  if (!current || (!S.studioAllExps && current.experiment !== S.experiment && !list.find(x => x.id === current.id))) {
    const defId = list.length ? (list.find(x => x.selected) || list[0]).id : defaultDesignForExp(S.experiment);
    S.selected = defId;
    current = designById.get(S.selected);
  }

  const shell = d3.select(root).append("div").attr("class", "studio-shell");

  // ---- Left Sidebar: Design Browser ----
  const side = shell.append("div").attr("class", "studio-sidebar");
  const sideTop = side.append("div").attr("class", "sidebar-top");

  const searchRow = sideTop.append("div").attr("class", "row");
  searchRow.append("input")
    .attr("type", "search")
    .attr("placeholder", "Filter designs by name, motif…")
    .style("flex", "1")
    .property("value", S.studioQuery)
    .on("input", function () {
      S.studioQuery = this.value;
      populateList();
    });

  const scopeRow = sideTop.append("div").attr("class", "row").style("justify-content", "space-between");
  const expCells = ATLAS.cells.filter(c => c.experiment === S.experiment);
  const cellSel = scopeRow.append("select").style("max-width", "175px")
    .property("disabled", S.studioAllExps)
    .on("change", function () {
      S.studioCell = this.value;
      populateList();
    });
  cellSel.append("option").attr("value", "all").text(`All cells (${expCells.length})`);
  expCells.forEach(c => {
    cellSel.append("option")
      .attr("value", c.cell)
      .property("selected", S.studioCell === c.cell)
      .text(`${designerName(c.designer)} · ${trunc(c.cell, 20)}`);
  });

  const sortSel = scopeRow.append("select").on("change", function () {
    S.studioSort = this.value;
    populateList();
  });
  [
    ["gen", "Sort: Gen"],
    ["test", "Sort: Test ↓"],
    ["val", "Sort: Val ↓"],
    ["calls", "Sort: Calls ↓"],
    ["stmts", "Sort: Size ↓"],
  ].forEach(([v, lbl]) => {
    sortSel.append("option").attr("value", v).property("selected", S.studioSort === v).text(lbl);
  });

  const pills = sideTop.append("div").attr("class", "filter-pills");
  STUDIO_FILTERS.forEach(f => {
    pills.append("button")
      .attr("class", "fpill" + (S.studioFilter === f.id ? " on" : ""))
      .text(f.label)
      .on("click", () => {
        S.studioFilter = f.id;
        renderStudioInPlace();
      });
  });

  const allToggle = sideTop.append("div").attr("class", "row").style("justify-content", "space-between");
  const countSpan = allToggle.append("span").attr("class", "small muted");
  const chkWrap = allToggle.append("label").attr("class", "small muted").style("cursor", "pointer");
  chkWrap.append("input")
    .attr("type", "checkbox")
    .property("checked", S.studioAllExps)
    .on("change", function () {
      S.studioAllExps = this.checked;
      renderStudioInPlace();
    });
  chkWrap.append("span").text(" All 11 collections");

  const listEl = side.append("div").attr("class", "design-list");

  function populateList() {
    const rows = filteredStudioDesigns();
    countSpan.text(`${rows.length} design${rows.length === 1 ? "" : "s"}`);
    listEl.selectAll("*").remove();
    rows.slice(0, 350).forEach(d => {
      const sc = scoreOrFallback(d);
      const item = listEl.append("div")
        .attr("class", "d-item" + (d.id === S.selected ? " sel" : ""))
        .on("click", () => selectDesignInStudio(d.id));
      const top = item.append("div").attr("class", "d-item-top");
      top.append("div").attr("class", "d-item-name").text(d.name || d.id);
      top.append("div").attr("class", "d-item-score")
        .style("color", d.seed ? "var(--muted)" : designerColor(d.designer))
        .text(fmtPct(sc));

      const sub = item.append("div").attr("class", "d-item-sub");
      if (d.selected) sub.append("span").attr("class", "mini-tag win").text("★ Winner");
      if (d.seed) sub.append("span").attr("class", "mini-tag").text("Seed");
      else sub.append("span").text(`${designerName(d.designer)} · g${d.generation}`);
      if (S.studioAllExps) sub.append("span").attr("class", "mini-tag").text(d.experiment);
      if (d.flags && d.flags.answerFirst) sub.append("span").attr("class", "mini-tag warn").text("ans-first");
    });
  }
  populateList();

  // ---- Main Workspace ----
  const mainCol = shell.append("div");
  if (!current) {
    mainCol.append("div").attr("class", "card").text("No design selected.");
    return;
  }

  const codeEntry = getCodeEntry(current);
  const siblings = designsByCell.get(current.cell) || [];
  const sibIdx = siblings.findIndex(x => x.id === current.id);
  const prevDesign = sibIdx > 0 ? siblings[sibIdx - 1] : null;
  const nextDesign = sibIdx >= 0 && sibIdx < siblings.length - 1 ? siblings[sibIdx + 1] : null;

  // Header & action bar card
  const headCard = mainCol.append("div").attr("class", "card");
  const headTop = headCard.append("div").attr("class", "card-head");
  const titleBox = headTop.append("div");
  titleBox.append("h2").style("font-size", "18px").text(current.name || current.id);
  const metaRow = titleBox.append("div").attr("class", "row").style("margin-top", "5px");
  metaRow.append("span")
    .attr("class", "badge")
    .style("background", designerColor(current.designer))
    .text(current.seed ? "Hand-designed Seed" : `Designer · ${designerName(current.designer)}`);
  const expMeta = expInfo(current.experiment);
  metaRow.append("span").attr("class", "badge ghost").text(`${expMeta ? expMeta.label : current.experiment} · worker ${expMeta ? expMeta.worker : "custom"}`);
  if (!current.seed) {
    metaRow.append("span").attr("class", "badge ghost").text(`gen ${current.generation}${current.attempt ? ` · attempt ${current.attempt}` : ""}`);
  }
  if (current.selected) {
    metaRow.append("span").attr("class", "badge").style("background", "var(--good)").text("★ Validation-Selected Winner");
  }
  metaRow.append("span").attr("class", "small muted").text(current.id);

  const actRow = headTop.append("div").attr("class", "card-opts");
  if (prevDesign) {
    actRow.append("button").attr("class", "btn sm")
      .text(`← ${prevDesign.seed ? "Seed" : "g" + prevDesign.generation}`)
      .on("click", () => selectDesignInStudio(prevDesign.id));
  }
  if (nextDesign) {
    actRow.append("button").attr("class", "btn sm")
      .text(`${nextDesign.seed ? "Seed" : "g" + nextDesign.generation} →`)
      .on("click", () => selectDesignInStudio(nextDesign.id));
  }
  actRow.append("button")
    .attr("class", "btn sm" + (S.compareMode ? " active" : ""))
    .text("⇄ Compare 2 Designs")
    .on("click", () => {
      S.compareMode = !S.compareMode;
      if (S.compareMode && !S.compareWith) {
        S.compareWith = pickDefaultComparison(current);
      }
      renderStudioInPlace();
    });
  actRow.append("button")
    .attr("class", "btn sm")
    .text("✎ Fork / Edit in Custom Studio")
    .on("click", () => openCustomModalWithCode(current.name + " (fork)", codeEntry.code));
  actRow.append("button")
    .attr("class", "btn sm")
    .text("JSON ↓")
    .on("click", () => exportDesignJson(current));

  // ---- Architecture Canvas (Single or Side-by-Side Compare) ----
  let codePreNode = null;
  let inspectorNode = null;

  if (!S.compareMode) {
    const graphHost = headCard.append("div").style("margin-top", "10px");
    inspectorNode = headCard.append("div").attr("class", "node-inspector").node();
    renderD3Architecture(graphHost.node(), current, {
      onSelectNode: n => {
        renderNodeInspector(inspectorNode, n, lines => {
          if (codePreNode) renderCodeBlock(codePreNode, codeEntry.code, lines);
        });
        if (codePreNode) {
          const hl = n ? [...(n.lines || []), ...(n.callLines || [])] : [];
          renderCodeBlock(codePreNode, codeEntry.code, hl);
        }
      },
    });
    const activeNode = S.selectedNodeId ? (getGraph(current)?.nodes || []).find(x => x.id === S.selectedNodeId) : null;
    renderNodeInspector(inspectorNode, activeNode, lines => {
      if (codePreNode) renderCodeBlock(codePreNode, codeEntry.code, lines);
    });
  } else {
    renderSideBySideComparison(headCard, current);
  }

  // ---- Bottom 2-Column Detail Grid ----
  const detailGrid = mainCol.append("div").attr("class", "detail-grid");
  const leftCol = detailGrid.append("div");
  const rightCol = detailGrid.append("div");

  // Metrics & Structural Card
  const metricsCard = leftCol.append("div").attr("class", "card");
  metricsCard.append("h3").text("Evaluation & Resource Profile");
  const stats = metricsCard.append("div").attr("class", "stats-grid");

  const addStat = (label, val, sub = "", cls = "") => {
    const b = stats.append("div").attr("class", "stat-box");
    b.append("div").attr("class", "l").text(label);
    b.append("div").attr("class", "v" + (cls ? " " + cls : "")).text(val);
    if (sub) b.append("div").attr("class", "s").text(sub);
  };
  addStat("Validation", fmtPct(current.validation), current.valCI ? `95% CI ${fmtPct(current.valCI[0])}–${fmtPct(current.valCI[1])}` : "");
  addStat("Test", fmtPct(current.test), current.testCI ? `95% CI ${fmtPct(current.testCI[0])}–${fmtPct(current.testCI[1])}` : "");
  if (current.vsStrongest) {
    const est = current.vsStrongest.estimate;
    addStat(
      "vs Strongest Seed",
      fmtPP(est),
      `[${current.vsStrongest.low >= 0 ? "+" : ""}${current.vsStrongest.low.toFixed(1)}, ${current.vsStrongest.high >= 0 ? "+" : ""}${current.vsStrongest.high.toFixed(1)}]`,
      est > 0 ? "pos" : est < 0 ? "neg" : ""
    );
  } else if (current.validation != null && current.test != null) {
    addStat("Test − Val Gap", fmtPP(current.test - current.validation));
  }
  addStat("LLM Calls / Q", fmtNum(current.calls));
  addStat("Tokens / Q", fmtNum(current.tokens));
  if (current.credits != null) addStat("Credits / Q", current.credits.toFixed(4));
  addStat("Agent Roles", fmtNum(current.flags && current.flags.roles), current.flags && current.flags.instances != null ? `${current.flags.instances} static instances` : "");

  // Active Motifs & Structural Flags
  metricsCard.append("h3").text("Building-Block Motifs");
  const mChips = metricsCard.append("div").attr("class", "motif-chips");
  (ATLAS.motifNames || Object.keys(MOTIF_LABELS)).forEach(m => {
    const has = (current.motifs || []).includes(m);
    mChips.append("span")
      .attr("class", "mchip" + (has ? "" : " off"))
      .text(MOTIF_LABELS[m] || m);
  });

  // Lineage Card
  metricsCard.append("h3").text("Genealogy & Stepping-Stone Links");
  const linDiv = metricsCard.append("div").attr("class", "small");
  if (current.seed) {
    linDiv.append("div").attr("class", "muted").text("Initial hand-designed seed scaffold in the ADAS archive.");
  } else {
    const p1 = current.parent ? designById.get(current.parent) : null;
    const p2 = current.parentExplicit ? designById.get(current.parentExplicit) : null;
    const row1 = linDiv.append("div");
    row1.html(`Closest earlier code (AST 4-gram Jaccard <b>${current.parentSim ?? "–"}</b>): `);
    if (p1) {
      row1.append("a").attr("class", "dlink").text(`${p1.name} (${p1.seed ? "seed" : "g" + p1.generation})`)
        .on("click", () => selectDesignInStudio(p1.id));
    } else row1.append("span").attr("class", "muted").text("none");

    const row2 = linDiv.append("div").style("margin-top", "4px");
    row2.html(`Explicitly named in designer rationale: `);
    if (p2) {
      row2.append("a").attr("class", "dlink").text(`${p2.name} (${p2.seed ? "seed" : "g" + p2.generation})`)
        .on("click", () => selectDesignInStudio(p2.id));
    } else row2.append("span").attr("class", "muted").text("none detected");
  }

  const kids = childrenOf.get(current.id) || [];
  if (kids.length) {
    const kRow = linDiv.append("div").style("margin-top", "6px");
    kRow.append("span").attr("class", "muted").text(`Closest ancestor to ${kids.length} later design${kids.length > 1 ? "s" : ""}: `);
    kids.slice(0, 8).forEach((k, idx) => {
      if (idx > 0) kRow.append("span").text(", ");
      kRow.append("a").attr("class", "dlink")
        .text(`g${k.generation} ${trunc(k.name, 24)}`)
        .on("click", () => selectDesignInStudio(k.id));
    });
  }

  // 12 Structural Features Table
  metricsCard.append("h3").text("Canonical AST Structural Features");
  const fTable = metricsCard.append("table").attr("class", "feat-table");
  const expPool = designsByExp.get(current.experiment) || ATLAS.designs;
  (ATLAS.featureNames || []).forEach(fname => {
    const val = (current.features && current.features[fname]) ?? 0;
    const maxV = d3.max(expPool, x => (x.features && x.features[fname]) || 0) || 1;
    const tr = fTable.append("tr");
    tr.append("td").text(fname.replace(/_/g, " "));
    tr.append("td").attr("class", "num").text(val);
    tr.append("td").style("width", "42%")
      .append("div").attr("class", "feat-bar-bg")
      .append("div").attr("class", "feat-bar")
      .style("width", `${Math.min(100, Math.round((val / maxV) * 100))}%`);
  });

  // Right Column: Designer Rationale + Synchronized Python Code
  const codeCard = rightCol.append("div").attr("class", "card");
  codeCard.append("h3").text("Designer's Rationale (thought)");
  codeCard.append("div").attr("class", "thought-box").html(renderMarkdownLite(codeEntry.thought));

  const codeHead = codeCard.append("div").attr("class", "row").style("justify-content", "space-between").style("margin", "14px 0 6px");
  codeHead.append("h3").style("margin", "0").text("Agent Implementation — forward(self, taskInfo)");
  const copyBtn = codeHead.append("button").attr("class", "btn sm").text("Copy Python")
    .on("click", function () {
      if (navigator.clipboard) navigator.clipboard.writeText(codeEntry.code || "");
      this.textContent = "Copied!";
      setTimeout(() => { this.textContent = "Copy Python"; }, 1200);
    });
  copyBtn.attr("title", "Copy forward() source code to clipboard");

  codePreNode = codeCard.append("pre").attr("class", "code-view").node();
  const activeNode = S.selectedNodeId ? (getGraph(current)?.nodes || []).find(x => x.id === S.selectedNodeId) : null;
  const initHl = activeNode ? [...(activeNode.lines || []), ...(activeNode.callLines || [])] : [];
  renderCodeBlock(codePreNode, codeEntry.code || "# No source code recorded.", initHl);
}

function pickDefaultComparison(d) {
  if (d.parent && designById.has(d.parent)) return d.parent;
  const cellItems = designsByCell.get(d.cell) || [];
  const seeds = cellItems.filter(x => x.seed);
  if (seeds.length) {
    const bestSeed = d3.greatest(seeds, s => scoreOrFallback(s) ?? 0);
    if (bestSeed && bestSeed.id !== d.id) return bestSeed.id;
  }
  const other = (designsByExp.get(d.experiment) || []).find(x => x.id !== d.id && x.selected);
  return other ? other.id : (ATLAS.designs.find(x => x.id !== d.id)?.id || null);
}

function renderSideBySideComparison(container, leftDesign) {
  const rightDesign = designById.get(S.compareWith) || designById.get(pickDefaultComparison(leftDesign));
  if (rightDesign) S.compareWith = rightDesign.id;

  const bar = container.append("div")
    .attr("class", "row")
    .style("margin", "10px 0")
    .style("padding", "8px 12px")
    .style("background", "var(--panel-alt)")
    .style("border", "1px solid var(--line)")
    .style("border-radius", "8px")
    .style("justify-content", "space-between");

  const presets = bar.append("div").attr("class", "row");
  presets.append("span").attr("class", "small muted").text("Compare against:");

  if (leftDesign.parent && designById.has(leftDesign.parent)) {
    presets.append("button").attr("class", "btn sm" + (S.compareWith === leftDesign.parent ? " active" : ""))
      .text("Closest Ancestor")
      .on("click", () => { S.compareWith = leftDesign.parent; renderStudioInPlace(); });
  }
  const cellSeeds = (designsByCell.get(leftDesign.cell) || []).filter(x => x.seed);
  if (cellSeeds.length) {
    const bestSeed = d3.greatest(cellSeeds, s => scoreOrFallback(s) ?? 0);
    if (bestSeed) {
      presets.append("button").attr("class", "btn sm" + (S.compareWith === bestSeed.id ? " active" : ""))
        .text(`Best Seed (${trunc(bestSeed.name, 18)})`)
        .on("click", () => { S.compareWith = bestSeed.id; renderStudioInPlace(); });
    }
  }

  const sel = presets.append("select").style("max-width", "310px")
    .on("change", function () {
      S.compareWith = this.value;
      renderStudioInPlace();
    });
  const candidates = (designsByExp.get(leftDesign.experiment) || []).slice(0, 250);
  if (rightDesign && !candidates.find(c => c.id === rightDesign.id)) candidates.unshift(rightDesign);
  candidates.forEach(c => {
    sel.append("option")
      .attr("value", c.id)
      .property("selected", rightDesign && c.id === rightDesign.id)
      .text(`${c.selected ? "★ " : ""}${designerName(c.designer)} · ${c.seed ? "seed" : "g" + c.generation} · ${trunc(c.name, 28)} (${fmtPct(scoreOrFallback(c))})`);
  });

  if (rightDesign) {
    const dTest = (leftDesign.test != null && rightDesign.test != null) ? (leftDesign.test - rightDesign.test) : null;
    const dVal = (leftDesign.validation != null && rightDesign.validation != null) ? (leftDesign.validation - rightDesign.validation) : null;
    bar.append("div").attr("class", "small")
      .html(
        `Δ Val: <b>${fmtPP(dVal)}</b> · Δ Test: <b class="${dTest > 0 ? "pos" : dTest < 0 ? "neg" : ""}">${fmtPP(dTest)}</b>`
      );
  }

  const grid = container.append("div").attr("class", "compare-grid");
  const colA = grid.append("div");
  colA.append("div").attr("class", "small").style("font-weight", 600).style("margin-bottom", "4px")
    .text(`A · ${leftDesign.name} (${fmtPct(scoreOrFallback(leftDesign))})`);
  const hostA = colA.append("div");
  renderD3Architecture(hostA.node(), leftDesign, { compact: true });

  const colB = grid.append("div");
  if (rightDesign) {
    const hdrB = colB.append("div").attr("class", "row").style("justify-content", "space-between").style("margin-bottom", "4px");
    hdrB.append("span").attr("class", "small").style("font-weight", 600)
      .text(`B · ${rightDesign.name} (${fmtPct(scoreOrFallback(rightDesign))})`);
    hdrB.append("a").attr("class", "dlink small").text("Make primary →")
      .on("click", () => selectDesignInStudio(rightDesign.id));
    const hostB = colB.append("div");
    renderD3Architecture(hostB.node(), rightDesign, { compact: true });
  }
}

function selectDesignInStudio(id) {
  const d = designById.get(id);
  if (!d) return;
  S.selected = d.id;
  S.selectedNodeId = null;
  if (!S.studioAllExps && d.experiment !== S.experiment) {
    S.experiment = d.experiment;
    S.studioCell = "all";
  }
  S.tab = "studio";
  closeDrawer();
  rerender();
}

function renderStudioInPlace() {
  const root = document.getElementById("view-root");
  root.innerHTML = "";
  renderStudio(root);
  updateUrlHash();
}
