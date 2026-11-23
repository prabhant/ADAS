/* 02_py_parser.js — Client-side static ADAS Python forward() & call_log.jsonl analyzer.
 *
 * Parses arbitrary user-pasted Python `def forward(self, taskInfo):` code or uploaded
 * archive JSON / .py / call_log.jsonl files directly in the browser without executing code.
 */

const PY_REASONING_FIELDS = new Set([
  "thinking", "reasoning", "rationale", "analysis", "explanation", "steps",
  "work", "scratchpad", "thought", "thoughts", "chain_of_thought", "solution_steps",
]);

function parsePythonDesign(code) {
  const src = String(code || "");
  if (!/\bdef\s+forward\s*\(/.test(src)) {
    return {
      graph: { error: "No `def forward(self, taskInfo):` function found in Python source." },
      features: {},
      motifs: [],
    };
  }

  const lines = src.split("\n");
  // Resolve multi-line string constants (`name = """..."""` or `'...'`) for prompt inspection.
  const stringVars = new Map();
  const strAssignRe = /^\s*([A-Za-z_]\w*)\s*=\s*(?:f|r)?("""[\s\S]*?"""|'''[\s\S]*?'''|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')/gm;
  let sm;
  while ((sm = strAssignRe.exec(src))) {
    const raw = sm[2];
    const unq = (raw.startsWith('"""') || raw.startsWith("'''")) ? raw.slice(3, -3) : raw.slice(1, -1);
    stringVars.set(sm[1], unq.replace(/\s+/g, " ").trim());
  }

  const intVars = new Map();
  lines.forEach(line => {
    const im = line.match(/^\s*([A-Za-z_]\w*)\s*=\s*(\d+)\s*(?:#.*)?$/);
    if (im) intVars.set(im[1], parseInt(im[2], 10));
  });

  // Extract balanced LLMAgentBase(...) construction calls with line numbers and variable bindings.
  const specs = new Map();
  const varToAgents = new Map();

  function lineOfOffset(offset) {
    let count = 1;
    for (let i = 0; i < offset && i < src.length; i++) if (src[i] === "\n") count++;
    return count;
  }

  function indentAtLine(ln) {
    const raw = lines[ln - 1] || "";
    const m = raw.match(/^(\s*)/);
    return m ? m[1].length : 0;
  }

  // Track indentation scopes for loops and branches.
  const loopScopes = [];
  const condScopes = [];
  lines.forEach((raw, idx) => {
    const trimmed = raw.replace(/#.*$/, "").trim();
    if (!trimmed) return;
    const indent = (raw.match(/^(\s*)/) || ["", ""])[1].length;
    const forM = trimmed.match(/^(?:async\s+)?for\s+.+?\s+in\s+(.+):$/);
    if (forM) {
      let mult = null;
      const rm = forM[1].match(/range\(\s*([A-Za-z_]\w*|\d+)(?:\s*,\s*([A-Za-z_]\w*|\d+))?\s*\)/);
      if (rm) {
        const a = /^\d+$/.test(rm[1]) ? parseInt(rm[1], 10) : intVars.get(rm[1]);
        const b = rm[2] ? (/^\d+$/.test(rm[2]) ? parseInt(rm[2], 10) : intVars.get(rm[2])) : null;
        if (a != null && !rm[2]) mult = a;
        else if (a != null && b != null) mult = Math.max(0, b - a);
      }
      loopScopes.push({ start: idx + 1, indent, mult, iterExpr: forM[1] });
    } else if (/^while\s+.+:$/.test(trimmed)) {
      loopScopes.push({ start: idx + 1, indent, mult: null, iterExpr: "" });
      condScopes.push({ start: idx + 1, indent, expr: trimmed });
    } else if (/^(?:if|elif)\s+.+:$/.test(trimmed)) {
      condScopes.push({ start: idx + 1, indent, expr: trimmed });
    }
  });

  function activeScopesAt(ln, scopes) {
    const active = [];
    for (const sc of scopes) {
      if (sc.start >= ln) continue;
      let broken = false;
      for (let k = sc.start; k < ln - 1; k++) {
        const t = (lines[k] || "").replace(/#.*$/, "").trim();
        if (!t) continue;
        const ind = ((lines[k] || "").match(/^(\s*)/) || ["", ""])[1].length;
        if (ind <= sc.indent) { broken = true; break; }
      }
      if (!broken && indentAtLine(ln) > sc.indent) active.push(sc);
    }
    return active;
  }

  function extractBalancedCall(startIdx) {
    let depth = 0, inStr = null, escNext = false;
    for (let i = startIdx; i < src.length; i++) {
      const ch = src[i];
      if (escNext) { escNext = false; continue; }
      if (inStr) {
        if (ch === "\\") escNext = true;
        else if (inStr.length === 3 && src.slice(i, i + 3) === inStr) { inStr = null; i += 2; }
        else if (inStr.length === 1 && ch === inStr) inStr = null;
        continue;
      }
      if (src.slice(i, i + 3) === '"""' || src.slice(i, i + 3) === "'''") { inStr = src.slice(i, i + 3); i += 2; continue; }
      if (ch === '"' || ch === "'") { inStr = ch; continue; }
      if (ch === "(") depth++;
      else if (ch === ")") {
        depth--;
        if (depth === 0) return src.slice(startIdx + 1, i);
      }
    }
    return "";
  }

  const ctorRe = /\bLLMAgentBase\s*\(/g;
  let cm;
  while ((cm = ctorRe.exec(src))) {
    const openParen = src.indexOf("(", cm.index);
    const argsText = extractBalancedCall(openParen);
    const ln = lineOfOffset(cm.index);

    // Output fields list: first `[...]`
    const fieldsMatch = argsText.match(/\[\s*([^\]]*)\]/);
    const fields = fieldsMatch
      ? fieldsMatch[1].split(",").map(s => s.trim().replace(/^['"]|['"]$/g, "")).filter(Boolean)
      : ["thinking", "answer"];

    // Agent name: second positional string or agent_name=...
    let label = "Agent";
    const kwName = argsText.match(/\bagent_name\s*=\s*(?:f)?(['"])(.*?)\1/);
    if (kwName) {
      label = kwName[2];
    } else if (fieldsMatch) {
      const afterFields = argsText.slice(fieldsMatch.index + fieldsMatch[0].length);
      const posName = afterFields.match(/^\s*,\s*(?:f)?(['"])(.*?)\1/);
      if (posName) label = posName[2];
    }
    label = label.replace(/\{[^}]+\}/g, "{…}").trim() || "Agent";

    let role = null;
    const roleM = argsText.match(/\brole\s*=\s*(?:f)?("""[\s\S]*?"""|'''[\s\S]*?'''|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|[A-Za-z_]\w*)/);
    if (roleM) {
      const rv = roleM[1];
      if (rv.startsWith('"') || rv.startsWith("'")) {
        role = (rv.length >= 6 && (rv.startsWith('"""') || rv.startsWith("'''"))) ? rv.slice(3, -3) : rv.slice(1, -1);
      } else {
        role = stringVars.get(rv) || "varies";
      }
    }

    let temperature = null;
    const tempM = argsText.match(/\btemperature\s*=\s*(\d+(?:\.\d+)?)/);
    if (tempM) temperature = parseFloat(tempM[1]);

    // Check comprehension multiplicity or enclosing loop multiplicity
    const lineText = lines[ln - 1] || "";
    let compMult = 1;
    const compRange = lineText.match(/for\s+.+?\s+in\s+range\(\s*([A-Za-z_]\w*|\d+)\s*\)/);
    if (compRange) {
      const v = /^\d+$/.test(compRange[1]) ? parseInt(compRange[1], 10) : intVars.get(compRange[1]);
      compMult = v != null ? v : null;
    }
    for (const ls of activeScopesAt(ln, loopScopes)) {
      compMult = (compMult == null || ls.mult == null) ? null : compMult * ls.mult;
    }

    const key = `agent:${label}|${fields.join(",")}`;
    if (!specs.has(key)) {
      specs.set(key, {
        key, label, fields, role, temperature,
        instances: 0, callSites: 0, inLoop: false, conditional: false, routed: false,
        lines: new Set(), callLines: new Set(), instructions: [],
      });
    }
    const spec = specs.get(key);
    spec.lines.add(ln);
    if (spec.instances != null) {
      spec.instances = compMult == null ? null : spec.instances + compMult;
    }

    // Bind left-hand variable on this line or enclosing multi-line list assignment
    let boundVar = null;
    const directAssign = lineText.match(/^\s*([A-Za-z_]\w*)\s*(?:\.\s*append\s*\(|=)/);
    if (directAssign) boundVar = directAssign[1];
    else {
      for (let back = ln - 2; back >= Math.max(0, ln - 18); back--) {
        const bm = (lines[back] || "").match(/^\s*([A-Za-z_]\w*)\s*=\s*[\[\(\{]/);
        if (bm) { boundVar = bm[1]; break; }
      }
    }
    if (boundVar) {
      if (!varToAgents.has(boundVar)) varToAgents.set(boundVar, new Set());
      varToAgents.get(boundVar).add(key);
    }
  }

  // Propagate loop iterator variables (`for agent in specialists:`)
  for (const ls of loopScopes) {
    const header = lines[ls.start - 1] || "";
    const fm = header.match(/for\s+([A-Za-z_]\w*(?:\s*,\s*[A-Za-z_]\w*)*)\s+in\s+(.+):/);
    if (!fm) continue;
    const targets = fm[1].split(",").map(s => s.trim());
    for (const [vName, agentKeys] of varToAgents.entries()) {
      if (new RegExp(`\\b${vName}\\b`).test(fm[2])) {
        const targetVar = targets[targets.length - 1];
        if (!varToAgents.has(targetVar)) varToAgents.set(targetVar, new Set());
        agentKeys.forEach(k => varToAgents.get(targetVar).add(k));
      }
    }
  }

  // Trace variable provenance and agent invocations line by line
  const env = new Map([["taskInfo", new Set(["task"])]]);
  const edgeMap = new Map();
  const opLines = { "op:select": new Set(), "op:exec": new Set() };
  const returnLines = new Set();

  function addEdge(srcId, dstId, kind = "data") {
    if (!srcId || !dstId) return;
    if (srcId === dstId && !srcId.startsWith("agent:")) return;
    const k = `${srcId}-->${dstId}`;
    if (!edgeMap.has(k)) edgeMap.set(k, { source: srcId, target: dstId, kinds: new Set() });
    edgeMap.get(k).kinds.add(kind);
  }

  function sourcesInExpr(expr) {
    const out = new Set();
    if (/\btaskInfo\b/.test(expr)) out.add("task");
    for (const [v, srcs] of env.entries()) {
      if (new RegExp(`\\b${v}\\b`).test(expr)) srcs.forEach(s => out.add(s));
    }
    return out;
  }

  // Run two passes so loop feedback flows resolve cleanly
  for (let pass = 0; pass < 2; pass++) {
    lines.forEach((raw, idx) => {
      const ln = idx + 1;
      const clean = raw.replace(/#.*$/, "");
      if (!clean.trim() || /\bLLMAgentBase\s*\(/.test(clean)) return;

      let invokedAgents = null;
      let callArgsText = "";
      for (const [vName, agentKeys] of varToAgents.entries()) {
        const callRe = new RegExp(`\\b${vName}(?:\\[[^\\]]*\\])?\\s*\\(`);
        const m = callRe.exec(clean);
        if (m) {
          invokedAgents = agentKeys;
          const absIdx = src.split("\n").slice(0, idx).join("\n").length + (idx > 0 ? 1 : 0) + m.index + m[0].length - 1;
          callArgsText = extractBalancedCall(absIdx);
          break;
        }
      }

      if (invokedAgents && invokedAgents.size) {
        const commaIdx = callArgsText.indexOf("]");
        const inputPart = commaIdx >= 0 ? callArgsText.slice(0, commaIdx + 1) : callArgsText;
        const inputs = sourcesInExpr(inputPart.length ? inputPart : callArgsText);
        if (!inputs.size) inputs.add("task");

        const activeLoops = activeScopesAt(ln, loopScopes);
        const activeConds = activeScopesAt(ln, condScopes);
        const condSources = new Set();
        activeConds.forEach(cs => sourcesInExpr(cs.expr).forEach(s => condSources.add(s)));

        // Resolve instruction prompt preview
        let instText = null;
        const afterInput = commaIdx >= 0 ? callArgsText.slice(commaIdx + 1) : "";
        const litInst = afterInput.match(/,\s*(?:instruction\s*=\s*)?(?:f)?(['"])(.*?)\1/);
        const varInst = afterInput.match(/,\s*(?:instruction\s*=\s*)?([A-Za-z_]\w*)/);
        if (litInst) instText = litInst[2];
        else if (varInst && stringVars.has(varInst[1])) instText = stringVars.get(varInst[1]);
        if (instText && instText.length > 220) instText = instText.slice(0, 219) + "…";

        for (const key of invokedAgents) {
          const spec = specs.get(key);
          if (pass === 0) {
            spec.callSites += 1;
            spec.callLines.add(ln);
            if (instText && !spec.instructions.includes(instText) && spec.instructions.length < 4) {
              spec.instructions.push(instText);
            }
          }
          if (activeLoops.length) spec.inLoop = true;
          if (activeConds.length) spec.conditional = true;
          for (const cs of condSources) {
            if (cs.startsWith("agent:") && cs !== key) {
              spec.routed = true;
              addEdge(cs, key, "control");
            }
          }
          inputs.forEach(inp => addEdge(inp, key, "data"));
        }

        const lhs = clean.match(/^\s*([A-Za-z_]\w*(?:\s*,\s*[A-Za-z_]\w*)*)\s*=/);
        if (lhs) {
          lhs[1].split(",").map(s => s.trim()).forEach(t => {
            if (t && t !== "_") env.set(t, new Set(invokedAgents));
          });
        }
        const appendM = clean.match(/^\s*([A-Za-z_]\w*)\s*\.\s*(?:append|extend)\s*\(/);
        if (appendM) {
          const cur = env.get(appendM[1]) || new Set();
          invokedAgents.forEach(k => cur.add(k));
          env.set(appendM[1], cur);
        }
        return;
      }

      // Detect Python voting / selection
      if (/\b(?:Counter|most_common|majority|majority_vote|mode|multimode|argmax)\b/.test(clean) ||
          /\b(?:max|min|sorted)\s*\([^)]*\bkey\s*=/.test(clean)) {
        const srcs = sourcesInExpr(clean);
        const agentSrcs = [...srcs].filter(s => s.startsWith("agent:") || s === "op:exec");
        if (agentSrcs.length) {
          agentSrcs.forEach(s => addEdge(s, "op:select", "data"));
          opLines["op:select"].add(ln);
          const lhs = clean.match(/^\s*([A-Za-z_]\w*)\s*=/);
          if (lhs) env.set(lhs[1], new Set(["op:select"]));
          return;
        }
      }

      // Detect code execution
      if (/\b(?:run_examples_and_get_feedback|get_test_output_from_code|exec|eval)\s*\(/.test(clean)) {
        const srcs = sourcesInExpr(clean);
        const agentSrcs = [...srcs].filter(s => s.startsWith("agent:") || s === "op:exec");
        if (agentSrcs.length) {
          srcs.forEach(s => addEdge(s, "op:exec", "data"));
          opLines["op:exec"].add(ln);
          const lhs = clean.match(/^\s*([A-Za-z_]\w*(?:\s*,\s*[A-Za-z_]\w*)*)\s*=/);
          if (lhs) lhs[1].split(",").map(s => s.trim()).forEach(t => env.set(t, new Set(["op:exec"])));
          return;
        }
      }

      // Container append / general assignment / return
      const app = clean.match(/^\s*([A-Za-z_]\w*)\s*\.\s*(?:append|extend|update)\s*\((.*)\)/);
      if (app) {
        const cur = env.get(app[1]) || new Set();
        sourcesInExpr(app[2]).forEach(s => cur.add(s));
        env.set(app[1], cur);
        return;
      }
      const ret = clean.match(/^\s*return\s+(.+)$/);
      if (ret) {
        returnLines.add(ln);
        const rSrcs = sourcesInExpr(ret[1]);
        rSrcs.forEach(s => addEdge(s, "output", "data"));
        return;
      }
      const asg = clean.match(/^\s*([A-Za-z_]\w*(?:\s*,\s*[A-Za-z_]\w*)*)\s*\+?=\s*(.+)$/);
      if (asg) {
        const rhsSrcs = sourcesInExpr(asg[2]);
        if (rhsSrcs.size) {
          asg[1].split(",").map(s => s.trim()).forEach(t => {
            const existing = clean.includes("+=") ? (env.get(t) || new Set()) : new Set();
            rhsSrcs.forEach(s => existing.add(s));
            env.set(t, existing);
          });
        }
      }
    });
  }

  const fwdLine = lines.findIndex(l => /\bdef\s+forward\s*\(/.test(l)) + 1;
  const nodes = [{ id: "task", type: "task", label: "Task", lines: fwdLine ? [fwdLine] : [] }];
  for (const spec of specs.values()) {
    if (spec.callSites === 0) continue;
    const ansIdx = spec.fields.indexOf("answer");
    const answerFirst = ansIdx === -1 ? null : !spec.fields.slice(0, ansIdx).some(f => PY_REASONING_FIELDS.has(f));
    nodes.push({
      id: spec.key,
      type: "agent",
      label: spec.label,
      members: 1,
      fields: spec.fields.slice(0, 8),
      role: spec.role ? spec.role.slice(0, 140) : null,
      temperature: spec.temperature,
      instances: spec.instances,
      callSites: spec.callSites,
      inLoop: spec.inLoop,
      conditional: spec.conditional,
      routed: spec.routed,
      answerFirst,
      lines: [...spec.lines].sort((a, b) => a - b),
      callLines: [...spec.callLines].sort((a, b) => a - b),
      instructions: spec.instructions,
    });
  }

  const usedIds = new Set();
  edgeMap.forEach(e => { usedIds.add(e.source); usedIds.add(e.target); });
  if (usedIds.has("op:select")) {
    nodes.push({ id: "op:select", type: "op", label: "Python: rank / vote", callLines: [...opLines["op:select"]] });
  }
  if (usedIds.has("op:exec")) {
    nodes.push({ id: "op:exec", type: "op", label: "Run worker-written code", callLines: [...opLines["op:exec"]] });
  }
  nodes.push({ id: "output", type: "output", label: "Answer", lines: [...returnLines].sort((a, b) => a - b) });

  const validIds = new Set(nodes.map(n => n.id));
  const edges = [];
  edgeMap.forEach(e => {
    if (validIds.has(e.source) && validIds.has(e.target)) {
      edges.push({
        source: e.source,
        target: e.target,
        kind: (e.kinds.size === 1 && e.kinds.has("control")) ? "control" : "data",
      });
    }
  });

  const agentNodes = nodes.filter(n => n.type === "agent");
  const selfLoops = new Set(edges.filter(e => e.source === e.target).map(e => e.source));
  const knownInst = agentNodes.filter(n => n.instances != null).map(n => n.instances);
  const stmts = lines.filter(l => {
    const t = l.replace(/#.*$/, "").trim();
    return t && !t.startsWith("def ");
  }).length;

  const flags = {
    roles: agentNodes.length,
    instances: knownInst.length === agentNodes.length ? knownInst.reduce((a, b) => a + b, 0) : null,
    parallel: agentNodes.some(n => (n.instances || 0) >= 2),
    iterative: agentNodes.some(n => selfLoops.has(n.id)),
    routing: agentNodes.some(n => n.routed),
    vote: validIds.has("op:select"),
    exec: validIds.has("op:exec"),
    answerFirst: agentNodes.some(n => n.answerFirst != null) ? !agentNodes.some(n => n.answerFirst === false) : null,
    directTask: edges.some(e => e.source === "task" && e.target === "output") && agentNodes.length === 0,
    statements: stmts,
  };

  const lowered = src.toLowerCase();
  const motifs = [];
  if (flags.parallel || agentNodes.length > 1) motifs.push("ensembling");
  if (flags.vote) motifs.push("majority_voting");
  if (flags.iterative || /\b(critique|feedback|reflect|refine)\b/.test(lowered)) motifs.push("critic_loop");
  if (new Set(agentNodes.map(n => n.role).filter(Boolean)).size >= 2 || agentNodes.length >= 2) motifs.push("role_specialization");
  if (/\b(sub-?problem|decompos|sub-?task)\b/.test(lowered)) motifs.push("decomposition");
  if (flags.routing) motifs.push("routing");
  if (/\b(verif|validate|check)\b/.test(lowered)) motifs.push("verification");
  if (loopScopes.length && /\b(break|return)\b/.test(src) && condScopes.length) motifs.push("early_exit");

  const features = {
    n_agent_sites: specs.size,
    n_agents_static: flags.instances || agentNodes.length,
    n_call_sites: agentNodes.reduce((s, n) => s + (n.callSites || 0), 0),
    max_loop_depth: loopScopes.length ? 1 : 0,
    n_branches: condScopes.length,
    has_dynamic_routing: flags.routing ? 1 : 0,
    n_distinct_roles: new Set(agentNodes.map(n => n.role || n.label)).size,
    n_output_fields: new Set(agentNodes.flatMap(n => n.fields || [])).size,
    has_aggregation: flags.vote ? 1 : 0,
    has_context_accumulation: flags.iterative ? 1 : 0,
    n_temperatures: new Set(agentNodes.map(n => n.temperature).filter(v => v != null)).size,
    n_statements: stmts,
  };

  return { graph: { nodes, edges, flags }, features, motifs };
}

/* Parse a call_log.jsonl file in the browser into per-generation runtime graphs */
function parseCallLogJsonl(jsonlText) {
  const byGen = new Map();
  for (const rawLine of String(jsonlText || "").split("\n")) {
    const line = rawLine.trim();
    if (!line) continue;
    let rec;
    try { rec = JSON.parse(line); } catch (_) { continue; }
    if (rec.phase && rec.phase !== "search") continue;
    const g = rec.generation;
    if (g == null) continue;
    if (!byGen.has(g)) byGen.set(g, []);
    byGen.get(g).push(rec);
  }

  const out = new Map();
  for (const [gen, records] of byGen.entries()) {
    const attempts = records.map(r => r.attempt).filter(a => typeof a === "number");
    const maxAtt = attempts.length ? Math.max(...attempts) : null;
    const filtered = maxAtt == null ? records : records.filter(r => r.attempt === maxAtt);
    const byQ = new Map();
    const hasQ = filtered.some(r => r.question_idx != null);
    if (hasQ) {
      for (const r of filtered) {
        if (!byQ.has(r.question_idx)) byQ.set(r.question_idx, []);
        byQ.get(r.question_idx).push(r);
      }
    } else {
      byQ.set(0, filtered);
    }
    const nQ = Math.max(byQ.size, 1);
    const roleMeta = new Map();
    const edgeCounts = new Map();
    const callCounts = new Map();

    for (const qRecs of byQ.values()) {
      qRecs.sort((a, b) => (a.t || 0) - (b.t || 0));
      const prod = new Map();
      const seq = [];
      const fed = new Set();
      for (const r of qRecs) {
        const name = (r.agent_name || "Agent").trim();
        const fields = Array.isArray(r.output_fields) ? r.output_fields : [];
        const nid = `agent:${name}|${fields.join(",") || "?"}`;
        prod.set(`${name} ${r.agent_id}`, nid);
        callCounts.set(nid, (callCounts.get(nid) || 0) + 1);
        if (!roleMeta.has(nid)) roleMeta.set(nid, { label: name, fields, temp: r.temperature, role: r.role });
        const authors = Array.isArray(r.input_authors) && r.input_authors.length ? r.input_authors : ["User"];
        for (const au of authors) {
          const src = (au === "User" || au === "user") ? "task" : prod.get(au);
          if (src) {
            const ek = `${src}-->${nid}`;
            edgeCounts.set(ek, (edgeCounts.get(ek) || 0) + 1);
            if (src !== nid && src !== "task") fed.add(src);
          }
        }
        seq.push(nid);
      }
      if (seq.length) {
        const sink = [...seq].reverse().find(id => !fed.has(id)) || seq[seq.length - 1];
        const ek = `${sink}-->output`;
        edgeCounts.set(ek, (edgeCounts.get(ek) || 0) + 1);
      }
    }

    const nodes = [{ id: "task", type: "task", label: "Task" }];
    for (const [nid, m] of roleMeta.entries()) {
      const cpq = +((callCounts.get(nid) || 0) / nQ).toFixed(2);
      nodes.push({
        id: nid, type: "agent", label: m.label, members: 1, fields: m.fields,
        role: m.role || null, temperature: m.temp ?? null, instances: null,
        callSites: cpq, callsPerQ: cpq,
        inLoop: edgeCounts.has(`${nid}-->${nid}`), conditional: false, routed: false, answerFirst: null,
      });
    }
    nodes.push({ id: "output", type: "output", label: "Answer" });
    const edges = [];
    for (const [ek, cnt] of edgeCounts.entries()) {
      const [source, target] = ek.split("-->");
      edges.push({ source, target, kind: "data", weight: +(cnt / nQ).toFixed(2) });
    }
    out.set(gen, {
      nodes, edges, runtime: true, nQuestions: hasQ ? nQ : null,
      flags: { roles: nodes.length - 2, iterative: edges.some(e => e.source === e.target) },
    });
  }
  return out;
}
