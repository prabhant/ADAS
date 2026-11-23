/* 07_init.js — App chrome, global search, tab navigation, deep-linking, and boot. */

const TABS = [
  { id: "studio", label: "01 · Architecture Studio", render: renderStudio },
  { id: "landscape", label: "02 · Landscape & Winners", render: renderLandscape },
  { id: "trajectories", label: "03 · Search Trajectories", render: renderTrajectories },
  { id: "lineage", label: "04 · Genealogy & Motifs", render: renderLineageView },
  { id: "atlas", label: "05 · Design Space & Trait Atlas", render: renderAtlasMapAndHeatmap },
];

function renderChrome() {
  const nDisc = ATLAS.designs.filter(d => !d.seed).length;
  const nSeed = ATLAS.designs.filter(d => d.seed).length;
  const nGraphs = Object.keys(ATLAS.graphs).length;
  document.getElementById("subtitle").textContent =
    `${nDisc.toLocaleString()} discovered + ${nSeed} seed designs across ${ATLAS.experiments.length} collections · ${nGraphs.toLocaleString()} unique static architectures`;

  segControl(document.getElementById("metric-seg"), [
    { value: "test", label: "Test" },
    { value: "val", label: "Validation" },
  ], S.metric, v => { S.metric = v; rerender(); });

  // Grouped collection selector
  const expSel = d3.select("#exp-select");
  expSel.selectAll("*").remove();
  const familyTitles = {
    custom: "Custom / Imported",
    vllm: "Open-Weight vLLM Panels (Snellius)",
    copilot: "GitHub Copilot SDK Panels",
    gpt35: "Original ADAS Paper Archives (GPT-3.5)",
  };
  for (const [fam, groupExps] of d3.groups(ATLAS.experiments, e => e.family || "other")) {
    const og = expSel.append("optgroup").attr("label", familyTitles[fam] || fam);
    groupExps.forEach(ex => {
      const cnt = (designsByExp.get(ex.id) || []).length;
      og.append("option")
        .attr("value", ex.id)
        .property("selected", ex.id === S.experiment)
        .text(`${ex.label} (${ex.worker}) — ${cnt} designs`);
    });
  }
  expSel.on("change", function () {
    S.experiment = this.value;
    S.studioCell = "all";
    S.hiddenDesigners.clear();
    S.selected = defaultDesignForExp(S.experiment);
    S.selectedNodeId = null;
    rerender();
  });

  const curExp = expInfo();
  document.getElementById("exp-protocol").textContent = curExp ? curExp.protocol : "";

  // Designer chips for active collection
  const designersInExp = [...new Set((designsByExp.get(S.experiment) || []).filter(d => !d.seed).map(d => d.designer))];
  const leg = d3.select("#designer-legend");
  leg.selectAll("*").remove();
  designersInExp.forEach(des => {
    leg.append("div")
      .attr("class", "chip" + (S.hiddenDesigners.has(des) ? " off" : ""))
      .html(`<span class="swatch" style="background:${designerColor(des)}"></span>${esc(designerName(des))}`)
      .on("click", ev => {
        if (ev.altKey || ev.metaKey) {
          const isSolo = S.hiddenDesigners.size === designersInExp.length - 1 && !S.hiddenDesigners.has(des);
          S.hiddenDesigners = new Set(isSolo ? [] : designersInExp.filter(x => x !== des));
        } else if (S.hiddenDesigners.has(des)) {
          S.hiddenDesigners.delete(des);
        } else {
          S.hiddenDesigners.add(des);
        }
        rerender();
      });
  });
  if (designersInExp.length > 1) {
    leg.append("span").attr("class", "muted small").style("margin-left", "auto").text("click to toggle · ⌥/⌘-click to solo");
  }

  // Tabs
  const tabs = d3.select("#tabs");
  tabs.selectAll("button").data(TABS, t => t.id).join("button")
    .attr("role", "tab")
    .attr("aria-selected", t => String(t.id === S.tab))
    .classed("on", t => t.id === S.tab)
    .text(t => t.label)
    .on("click", (ev, t) => {
      if (t.id !== S.tab) {
        S.tab = t.id;
        if (S.tab === "studio") closeDrawer();
        rerender();
      }
    });
}

function rerender() {
  hideTip();
  renderChrome();
  const root = document.getElementById("view-root");
  root.innerHTML = "";
  const activeTab = TABS.find(t => t.id === S.tab) || TABS[0];
  try {
    activeTab.render(root);
  } catch (err) {
    console.error(err);
    root.innerHTML = `<div class="card"><b>Error rendering ${esc(activeTab.label)}:</b> ${esc(err && err.message ? err.message : String(err))}</div>`;
  }
  updateUrlHash();
}

/* Global instant search bar */
function initGlobalSearch() {
  const input = document.getElementById("global-search");
  const drop = document.getElementById("search-results");

  input.addEventListener("input", () => {
    const q = input.value.trim().toLowerCase();
    if (!q) {
      drop.classList.add("hidden");
      return;
    }
    const hits = [];
    for (const d of ATLAS.designs) {
      const hay = `${d.name || ""} ${d.id} ${d.cell} ${d.experiment} ${d.designer} ${(d.motifs || []).join(" ")}`.toLowerCase();
      if (hay.includes(q)) {
        hits.push(d);
        if (hits.length >= 24) break;
      }
    }
    drop.innerHTML = "";
    if (!hits.length) {
      drop.innerHTML = `<div class="small muted" style="padding:8px 10px">No matching designs found across ${ATLAS.designs.length} entries.</div>`;
    } else {
      hits.forEach(d => {
        const div = document.createElement("div");
        div.className = "search-item";
        div.innerHTML = `
          <div>
            <div class="si-title">${d.selected ? "★ " : ""}${esc(d.name || d.id)}</div>
            <div class="si-sub">${esc(d.experiment)} · ${esc(designerName(d.designer))} · ${d.seed ? "seed" : "gen " + d.generation}</div>
          </div>
          <div class="si-score">${fmtPct(scoreOrFallback(d))}</div>
        `;
        div.addEventListener("click", () => {
          drop.classList.add("hidden");
          input.value = "";
          selectDesignInStudio(d.id);
        });
        drop.appendChild(div);
      });
    }
    drop.classList.remove("hidden");
  });

  document.addEventListener("click", ev => {
    if (!ev.target.closest(".global-search-wrap")) drop.classList.add("hidden");
  });
}

function restoreStateFromHash() {
  const raw = location.hash.replace(/^#/, "");
  if (!raw) {
    S.selected = defaultDesignForExp(S.experiment);
    return;
  }
  const params = new URLSearchParams(raw);
  const exp = params.get("exp");
  if (exp && expById.has(exp)) S.experiment = exp;
  const tab = params.get("tab");
  if (tab && TABS.some(t => t.id === tab)) S.tab = tab;
  const did = params.get("design");
  if (did && designById.has(did)) {
    const d = designById.get(did);
    S.experiment = d.experiment;
    S.selected = d.id;
  } else {
    S.selected = defaultDesignForExp(S.experiment);
  }
}

function initThemeAndShortcuts() {
  const themeBtn = document.getElementById("theme-btn");
  const applyTheme = mode => {
    document.documentElement.setAttribute("data-theme", mode);
    themeBtn.textContent = mode === "dark" ? "Light" : "Dark";
  };
  if (window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches) {
    applyTheme("dark");
  }
  themeBtn.addEventListener("click", () => {
    const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
    applyTheme(next);
    rerender();
  });

  document.addEventListener("keydown", ev => {
    const tag = (ev.target && ev.target.tagName) || "";
    const inInput = tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT";
    if (ev.key === "Escape") {
      closeCustomModal();
      closeDrawer();
      document.getElementById("search-results").classList.add("hidden");
      return;
    }
    if ((ev.key === "/" && !inInput) || ((ev.metaKey || ev.ctrlKey) && ev.key.toLowerCase() === "k")) {
      ev.preventDefault();
      document.getElementById("global-search").focus();
    }
  });

  let rTimer = null;
  let prevW = window.innerWidth;
  window.addEventListener("resize", () => {
    if (Math.abs(window.innerWidth - prevW) < 8) return;
    prevW = window.innerWidth;
    clearTimeout(rTimer);
    rTimer = setTimeout(() => rerender(), 160);
  });
}

/* Boot */
rebuildIndexes();
initCustomModal();
initGlobalSearch();
initThemeAndShortcuts();
restoreStateFromHash();
rerender();
