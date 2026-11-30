// ---- Boot: routing, theme, export ----------------------------------------------------
const VIEWS = ["overview", "questions", "crossover", "panels", "atlas", "space", "controls", "copilot", "failures", "headroom", "original", "evidence"];
const RENDER = {
  overview: renderOverview, questions: renderQuestions, crossover: renderCrossover, panels: renderPanels, atlas: renderAtlas, space: renderSpace, controls: renderControls, copilot: renderCopilot,
  failures: renderFailures, headroom: renderHeadroom, original: renderOriginal, evidence: renderEvidence,
};
function renderCurrent() {
  try {
    RENDER[state.view]();
  } catch (error) {
    console.error(error);
    const panel = $(`#view-${state.view}`);
    if (panel && !panel.querySelector(".render-error")) {
      const notice = el("div", `This view could not render: ${error.message}`, "notice render-error");
      panel.prepend(notice);
    }
  }
}
function setView(view, updateHash = true) {
  if (!VIEWS.includes(view)) view = "overview";
  hideTip();
  state.view = view;
  $$(".tab").forEach(button => {
    const active = button.dataset.view === view;
    button.setAttribute("aria-selected", String(active));
    button.tabIndex = active ? 0 : -1;
  });
  $$('[role="tabpanel"]').forEach(panel => { panel.hidden = panel.id !== `view-${view}`; });
  if (updateHash) history.replaceState(null, "", `#${view}`);
  renderCurrent();
}
$$(".tab").forEach((button, index, tabs) => {
  button.addEventListener("click", () => setView(button.dataset.view));
  button.addEventListener("keydown", event => {
    let next;
    if (event.key === "ArrowRight") next = (index + 1) % tabs.length;
    if (event.key === "ArrowLeft") next = (index + tabs.length - 1) % tabs.length;
    if (event.key === "Home") next = 0;
    if (event.key === "End") next = tabs.length - 1;
    if (next != null) { event.preventDefault(); tabs[next].focus(); setView(tabs[next].dataset.view); }
  });
});
$("#original-selection").addEventListener("change", event => { state.originalSelection = event.target.value; renderOriginalSummary(); });
$("#archive-domain").addEventListener("change", event => { state.domain = event.target.value; state.agent = originalWinner(state.domain).id; state.agentQuery = ""; $("#agent-search").value = ""; renderArchive(); });
$("#archive-metric").addEventListener("change", event => { state.archiveMetric = event.target.value; renderArchiveChart(); });
$("#agent-search").addEventListener("input", event => { state.agentQuery = event.target.value; renderAgentList(); });
$("#transfer-mode").addEventListener("change", event => { state.transferMode = event.target.value; renderTransfer(); });
function updateThemeButton() { $("#theme-toggle").textContent = document.documentElement.dataset.theme === "dark" ? "Light mode" : "Dark mode"; }
$("#theme-toggle").addEventListener("click", () => {
  document.documentElement.dataset.theme = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  updateThemeButton();
  renderCurrent();
});
$("#export-data").addEventListener("click", () => {
  const {sources, original, ...summary} = DATA;
  const blob = new Blob([JSON.stringify(summary, null, 2)], {type: "application/json"});
  const url = URL.createObjectURL(blob), anchor = el("a");
  anchor.href = url;
  anchor.download = "adas-results-explorer-data.json";
  anchor.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});
let resizeTimer, lastWidth = innerWidth;
window.addEventListener("resize", () => {
  if (Math.abs(innerWidth - lastWidth) < 4) return;
  lastWidth = innerWidth;
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => { const y = scrollY; renderCurrent(); scrollTo(0, y); }, 120);
});
window.addEventListener("hashchange", () => setView(location.hash.slice(1), false));
renderChrome();
updateThemeButton();
setView(location.hash.slice(1) || "overview", false);
loadAtlas().catch(() => {});
