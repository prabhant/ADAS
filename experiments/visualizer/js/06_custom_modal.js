/* 06_custom_modal.js — Live client-side Python forward() & ADAS archive/call_log loader. */

const CUSTOM_TEMPLATES = {
  debate: {
    name: "Multi-Specialist Debate + Judge",
    code: `def forward(self, taskInfo):
    round1_prompt = "Analyze the problem from your specialist perspective and propose a rigorous solution."
    round2_prompt = "Review the other specialists' arguments, correct any flaws, and refine your answer."
    judge_prompt = "Synthesize all specialist debate rounds and output the verified final answer."

    specialists = [
        LLMAgentBase(['thinking', 'answer'], 'Analytical Specialist', role='Focus on formal structure and equations.', temperature=0.7),
        LLMAgentBase(['thinking', 'answer'], 'Empirical Verifier', role='Check edge cases and concrete counterexamples.', temperature=0.7),
        LLMAgentBase(['thinking', 'answer'], 'Commonsense Auditor', role='Verify units, bounds, and question constraints.', temperature=0.7),
    ]

    r1_outputs = []
    for agent in specialists:
        r1_outputs.extend(agent([taskInfo], round1_prompt))

    r2_outputs = []
    for agent in specialists:
        r2_outputs.extend(agent([taskInfo] + r1_outputs, round2_prompt))

    judge = LLMAgentBase(['thinking', 'answer'], 'Final Synthesis Judge', temperature=0.1)
    thinking, answer = judge([taskInfo] + r2_outputs, judge_prompt)
    return answer`,
  },
  router: {
    name: "Question Router + Ensemble Majority Vote",
    code: `def forward(self, taskInfo):
    route_prompt = "Classify this question as 'arithmetic' or 'extractive' in qtype."
    router = LLMAgentBase(['thinking', 'qtype'], 'Question Router', temperature=0.0)
    _, qtype = router([taskInfo], route_prompt)

    math_prompt = "Write out every numerical step explicitly before giving the final answer."
    span_prompt = "Locate the exact span in the passage and verify entity alignment."

    solvers = [LLMAgentBase(['thinking', 'answer'], 'Ensemble Solver', temperature=0.8) for _ in range(5)]
    answers = []
    for solver in solvers:
        if 'arith' in str(qtype.content).lower():
            _, ans = solver([taskInfo, qtype], math_prompt)
        else:
            _, ans = solver([taskInfo, qtype], span_prompt)
        answers.append(ans)

    counts = Counter(str(a.content).strip() for a in answers)
    best_text = counts.most_common(1)[0][0]
    return next(a for a in answers if str(a.content).strip() == best_text)`,
  },
  reflexion: {
    name: "Iterative Critic-Refiner Loop",
    code: `def forward(self, taskInfo):
    solve_prompt = "Solve the task step-by-step and state your answer clearly."
    critic_prompt = "Audit the candidate reasoning for logical errors. Output 'True' in valid only if completely sound."
    refine_prompt = "Address every issue raised in the critique and produce a corrected solution."

    solver = LLMAgentBase(['thinking', 'answer'], 'Primary Reasoner', temperature=0.4)
    critic = LLMAgentBase(['thinking', 'feedback', 'valid'], 'Verification Critic', temperature=0.1)

    thinking, answer = solver([taskInfo], solve_prompt)
    for _ in range(3):
        c_think, feedback, valid = critic([taskInfo, thinking, answer], critic_prompt)
        if 'true' in str(valid.content).lower():
            break
        thinking, answer = solver([taskInfo, thinking, answer, feedback], refine_prompt)
    return answer`,
  },
  codeexec: {
    name: "ARC Code Synthesis + Execution Feedback",
    code: `def forward(self, taskInfo):
    rule_prompt = "Induce the exact grid transformation rule shared by all training pairs."
    code_prompt = "Implement transform(grid) in Python following the induced rule."
    repair_prompt = "Inspect the execution failure on training examples and fix transform(grid)."

    extractor = LLMAgentBase(['thinking', 'rule'], 'Rule Inducer', temperature=0.2)
    coder = LLMAgentBase(['thinking', 'code'], 'Program Synthesizer', temperature=0.6)

    _, rule = extractor([taskInfo], rule_prompt)
    _, code_info = coder([taskInfo, rule], code_prompt)

    for _ in range(4):
        feedback, passed = self.run_examples_and_get_feedback(code_info)
        if passed:
            break
        _, code_info = coder([taskInfo, rule, code_info, feedback], repair_prompt)

    output = self.get_test_output_from_code(code_info)
    return output`,
  },
};

let customCounter = 0;

function ensureCustomExperiment(expId = "custom", label = "Custom / Imported Designs") {
  if (!expById.has(expId)) {
    const exp = {
      id: expId,
      label,
      worker: "custom",
      family: "custom",
      metric: "accuracy",
      protocol: "Visualised offline in browser (static AST / uploaded archive)",
      strongestSeed: "Chain-of-Thought",
    };
    ATLAS.experiments.unshift(exp);
    expById.set(expId, exp);
    designsByExp.set(expId, []);
  }
  const cellId = `${expId}_cell`;
  if (!cellById.has(cellId)) {
    const cell = {
      cell: cellId,
      experiment: expId,
      designer: "custom",
      label,
      generations: 0,
      selected: null,
      selectedName: null,
      selectedGeneration: 1,
      validation: null,
      test: null,
      vsStrongest: null,
    };
    ATLAS.cells.unshift(cell);
    cellById.set(cellId, cell);
    designsByCell.set(cellId, []);
  }
  return { expId, cellId };
}

function registerCustomDesign({ name, code, thought = "", validation = null, test = null, generation = null, seed = false, expId = "custom", expLabel = "Custom / Imported Designs", calls = null, tokens = null }) {
  const { cellId } = ensureCustomExperiment(expId, expLabel);
  const parsed = parsePythonDesign(code);
  const id = `custom-${++customCounter}`;
  const hash = `custom_${id}`;

  ATLAS.graphs[hash] = parsed.graph;
  CODE_STORE[hash] = { code, thought: thought || "Visualised in browser via client-side static AST analyzer." };

  const genVal = generation != null ? generation : customCounter;
  const record = {
    id,
    cell: cellId,
    experiment: expId,
    designer: seed ? "seed" : "custom",
    name: name || `Custom Design ${customCounter}`,
    generation: seed ? "initial" : genVal,
    attempt: 1,
    seed: Boolean(seed),
    selected: !seed,
    validation,
    test,
    calls,
    tokens,
    credits: null,
    vsStrongest: null,
    broken: false,
    hash,
    flags: parsed.graph.flags || {},
    features: parsed.features || {},
    motifs: parsed.motifs || [],
    pca: [0, 0],
    parent: null,
    parentSim: null,
    parentExplicit: null,
  };

  ATLAS.designs.push(record);
  const cell = cellById.get(cellId);
  cell.generations = ATLAS.designs.filter(d => d.cell === cellId && !d.seed).length;
  cell.selected = record.id;
  cell.selectedName = record.name;
  cell.selectedGeneration = record.generation;

  rebuildIndexes();
  return record;
}

function openCustomModalWithCode(title, code) {
  const modal = document.getElementById("custom-modal");
  const nameInput = document.getElementById("custom-name");
  const codeInput = document.getElementById("custom-code");
  const statusEl = document.getElementById("custom-parse-status");
  if (title) nameInput.value = title;
  if (code) codeInput.value = code;
  statusEl.textContent = "";
  modal.classList.remove("hidden");
  codeInput.focus();
}

function closeCustomModal() {
  document.getElementById("custom-modal").classList.add("hidden");
}

function parseArchiveScore(val) {
  if (typeof val === "number") return val <= 1.0 ? +(val * 100).toFixed(2) : +val.toFixed(2);
  if (typeof val === "string") {
    const m = val.match(/Median:\s*([\d.]+)%/);
    if (m) return parseFloat(m[1]);
  }
  return null;
}

async function handleUploadedFiles(fileList) {
  const files = Array.from(fileList || []);
  if (!files.length) return;
  const statusEl = document.getElementById("custom-parse-status");
  let lastDesign = null;
  let importedCount = 0;

  for (const file of files) {
    const text = await file.text();
    if (file.name.endsWith(".py")) {
      lastDesign = registerCustomDesign({
        name: file.name.replace(/\.py$/, ""),
        code: text,
        thought: `Imported from Python file \`${file.name}\`.`,
      });
      importedCount++;
    } else if (file.name.endsWith(".jsonl")) {
      const rtMap = parseCallLogJsonl(text);
      const cellGuess = file.name.replace(/_call_log\.jsonl$/, "");
      let matched = 0;
      for (const d of ATLAS.designs) {
        if ((d.cell === cellGuess || d.id === S.selected) && rtMap.has(d.generation)) {
          runtimeGraphsByDesign.set(d.id, rtMap.get(d.generation));
          matched++;
        }
      }
      if (!matched && S.selected && rtMap.size) {
        runtimeGraphsByDesign.set(S.selected, [...rtMap.values()][0]);
        matched = 1;
      }
      S.useRuntime = matched > 0;
      statusEl.textContent = `Loaded runtime call log (${rtMap.size} generation trace(s) attached).`;
      closeCustomModal();
      rerender();
      return;
    } else if (file.name.endsWith(".json")) {
      let data;
      try { data = JSON.parse(text); } catch (err) {
        statusEl.textContent = `Invalid JSON in ${file.name}: ${err.message}`;
        continue;
      }
      const entries = Array.isArray(data) ? data : (Array.isArray(data.designs) ? data.designs : [data]);
      const stem = file.name.replace(/(?:_run_archive)?\.json$/, "");
      const expId = `import-${stem}`;
      for (let i = 0; i < entries.length; i++) {
        const e = entries[i];
        if (!e || !e.code) continue;
        const val = Array.isArray(e.valid_per_question) && e.valid_per_question.length
          ? +(100 * d3.mean(e.valid_per_question)).toFixed(2)
          : parseArchiveScore(e.validation ?? e.fitness);
        const tst = Array.isArray(e.test_per_question) && e.test_per_question.length
          ? +(100 * d3.mean(e.test_per_question)).toFixed(2)
          : parseArchiveScore(e.test ?? e.test_fitness);
        const res = e.resource || {};
        lastDesign = registerCustomDesign({
          name: e.name || `${stem} #${i}`,
          code: e.code,
          thought: typeof e.thought === "object" && e.thought ? JSON.stringify(e.thought, null, 2) : (e.thought || ""),
          validation: val,
          test: tst,
          generation: e.generation,
          seed: e.generation === "initial" || Boolean(e.seed),
          expId,
          expLabel: `Imported · ${stem}`,
          calls: res.calls_per_question != null ? +res.calls_per_question.toFixed(2) : (e.calls ?? null),
          tokens: res.tokens_per_question != null ? Math.round(res.tokens_per_question) : (e.tokens ?? null),
        });
        importedCount++;
      }
    }
  }

  if (lastDesign) {
    S.experiment = lastDesign.experiment;
    S.studioCell = "all";
    S.studioFilter = "all";
    S.selected = lastDesign.id;
    S.tab = "studio";
    closeCustomModal();
    rerender();
  } else if (!importedCount) {
    statusEl.textContent = "No agent designs with `code` found in the selected file(s).";
  }
}

function initCustomModal() {
  const codeInput = document.getElementById("custom-code");
  const nameInput = document.getElementById("custom-name");
  const statusEl = document.getElementById("custom-parse-status");

  codeInput.value = CUSTOM_TEMPLATES.debate.code;
  nameInput.value = CUSTOM_TEMPLATES.debate.name;

  document.getElementById("open-loader-btn").addEventListener("click", () => {
    openCustomModalWithCode(null, null);
  });
  document.getElementById("modal-close-btn").addEventListener("click", closeCustomModal);
  document.getElementById("custom-modal").addEventListener("click", ev => {
    if (ev.target.id === "custom-modal") closeCustomModal();
  });

  document.querySelectorAll("[data-tpl]").forEach(btn => {
    btn.addEventListener("click", () => {
      const tpl = CUSTOM_TEMPLATES[btn.dataset.tpl];
      if (tpl) {
        nameInput.value = tpl.name;
        codeInput.value = tpl.code;
        statusEl.textContent = `Loaded template: ${tpl.name}`;
      }
    });
  });

  document.getElementById("visualise-code-btn").addEventListener("click", () => {
    const code = codeInput.value;
    const check = parsePythonDesign(code);
    if (check.graph.error) {
      statusEl.textContent = check.graph.error;
      statusEl.style.color = "var(--bad)";
      return;
    }
    statusEl.style.color = "";
    const rec = registerCustomDesign({
      name: nameInput.value.trim() || "Custom Agent Design",
      code,
    });
    S.experiment = rec.experiment;
    S.studioCell = "all";
    S.studioFilter = "all";
    S.selected = rec.id;
    S.tab = "studio";
    closeCustomModal();
    rerender();
  });

  const dz = document.getElementById("file-dropzone");
  const fileIn = document.getElementById("file-input");
  dz.addEventListener("click", () => fileIn.click());
  fileIn.addEventListener("change", () => handleUploadedFiles(fileIn.files));
  dz.addEventListener("dragover", ev => { ev.preventDefault(); dz.classList.add("dragover"); });
  dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
  dz.addEventListener("drop", ev => {
    ev.preventDefault();
    dz.classList.remove("dragover");
    handleUploadedFiles(ev.dataTransfer.files);
  });
}
