"""Batch 15 reviewer controls: the tables for findings.md.

    python -m experiments.analysis.controls_report [--results_root experiments/results]

A  Is the DROP panel's gain answer format? CoT, format-CoT and Qwen3.5-27B's selected
   design re-run side by side on Mistral-7B's 800 test questions, plus the worker-free
   check of every DROP panel design.
B  Qwen3-30B-A3B reasoning natively on MGSM against the JSON-forced worker the MGSM
   panel searched over.
C  A blind, stock-format designer (pmg_qwen3.5-35b-a3b_stock) against the informed,
   strict-schema run of the same designer and against the hand-designed agents.

Every interval is a paired bootstrap over questions (4,000 resamples, 95%). Selection
is on validation only, earliest generation on ties.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from typing import Dict, List, Optional

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RNG = np.random.default_rng(0)
DEBATE, SC, COT = "LLM Debate", "Self-Consistency with Chain-of-Thought", "Chain-of-Thought"
FORMAT_COT = "Chain-of-Thought, minimal answer format"
DROP_CELLS = ["pdr_gpt-oss-120b_a", "pdr_qwen3.5-27b_a", "pdr_qwen3.5-35b-a3b_a"]


def load(path):
    with open(path) as handle:
        return json.load(handle)


def paired(a, b, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    d = np.asarray(a, float) - np.asarray(b, float)
    boots = d[rng.integers(0, len(d), size=(n, len(d)))].mean(axis=1)
    return d.mean(), np.percentile(boots, 2.5), np.percentile(boots, 97.5)


def ci(t) -> str:
    return "-" if t is None else f"{100 * t[0]:+.1f} [{100 * t[1]:+.1f}, {100 * t[2]:+.1f}]"


def pct(x) -> str:
    return "-" if x is None else f"{100 * x:.1f}%"


def table(header: List[str], rows: List[List[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


class Cell:
    def __init__(self, root: str, cell: str):
        self.cell, self.dir = cell, os.path.join(root, cell)
        archive = os.path.join(self.dir, f"{cell}_run_archive.json")
        evaluated = os.path.join(self.dir, f"{cell}_run_archive_evaluate.json")
        self.archive = load(archive) if os.path.exists(archive) else []
        self.evaluated = load(evaluated) if os.path.exists(evaluated) else []

    def test(self, i: int) -> Optional[np.ndarray]:
        if i < len(self.evaluated) and self.evaluated[i].get("test_per_question") and not self.evaluated[i].get("test_error"):
            return np.asarray(self.evaluated[i]["test_per_question"], float)
        return None

    def index(self, name: str) -> Optional[int]:
        return next((i for i, e in enumerate(self.archive) if e.get("name") == name), None)

    def test_of(self, name: str) -> Optional[np.ndarray]:
        i = self.index(name)
        return None if i is None else self.test(i)

    def generated(self) -> List[int]:
        return [i for i, e in enumerate(self.archive) if isinstance(e.get("generation"), int)]

    def selected(self) -> Optional[int]:
        gens = self.generated()
        if not gens:
            return None
        return max(gens, key=lambda i: (self.archive[i].get("raw_median_accuracy", 0.0), -self.archive[i]["generation"]))


def pooled_seed(cells: List[Cell], name: str) -> Optional[np.ndarray]:
    vecs = [c.test_of(name) for c in cells]
    vecs = [v for v in vecs if v is not None]
    return np.mean(vecs, axis=0) if vecs else None


def answer_first(code: str) -> bool:
    """True when no LLMAgentBase in the design lists a reasoning field ahead of its answer field."""
    import ast
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    reasoning_first = False
    saw = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "LLMAgentBase":
            fields = node.args[0] if node.args else next((k.value for k in node.keywords if k.arg == "output_fields"), None)
            if not isinstance(fields, ast.List):
                continue
            names = [e.value for e in fields.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)]
            answers = [j for j, n in enumerate(names) if "answer" in n.lower()]
            if not answers:
                continue
            saw = True
            if any(j < answers[0] for j, n in enumerate(names) if "answer" not in n.lower()):
                reasoning_first = True
    return saw and not reasoning_first


# ---------------------------------------------------------------------------
# A
# ---------------------------------------------------------------------------

def check_a(root: str) -> str:
    out = ["## A. DROP, Mistral-7B worker: answer format, and worker-free answers\n"]
    ctl = Cell(root, "ctl_formatcot_drop_mistral-7b")
    panel = [Cell(root, c) for c in DROP_CELLS]
    if ctl.evaluated:
        cot, fmt = ctl.test_of(COT), ctl.test_of(FORMAT_COT)
        design_i = next((i for i, e in enumerate(ctl.archive) if isinstance(e.get("generation"), int)), None)
        design = ctl.test(design_i) if design_i is not None else None
        rows = []
        for label, vec in (("Chain-of-Thought (seed)", cot), ("Format-CoT", fmt),
                           (f"Qwen3.5-27B selection: {ctl.archive[design_i]['name']} (gen {ctl.archive[design_i]['generation']})"
                            if design_i is not None else "selected design", design)):
            rows.append([label, pct(None if vec is None else vec.mean()),
                         "-" if vec is None else f"{int((vec == 0).sum())}"])
        out.append("Same cell, same 800 test questions, one pass each.\n")
        out.append(table(["Agent", "Test F1", "Questions at F1 0"], rows))
        if cot is not None and fmt is not None:
            out.append(f"\n* Format-CoT vs CoT: {ci(paired(fmt, cot))}")
        if design is not None and fmt is not None:
            out.append(f"* Selected design vs format-CoT: {ci(paired(design, fmt))}")
        if design is not None and cot is not None:
            out.append(f"* Selected design vs CoT: {ci(paired(design, cot))}")
        for name in (SC, DEBATE):
            ref = pooled_seed(panel, name)
            if ref is not None and fmt is not None:
                out.append(f"* Format-CoT vs {name} pooled over the 3 panel cells ({pct(ref.mean())}): {ci(paired(fmt, ref))}")
        prior = [c.test(c.selected()) for c in panel if c.cell == "pdr_qwen3.5-27b_a"]
        if prior and prior[0] is not None and design is not None:
            out.append(f"* The selected design's panel run vs this re-run: {pct(prior[0].mean())} vs {pct(design.mean())} "
                       f"(re-run noise {ci(paired(design, prior[0]))})")
        cot_runs = [c.test_of(COT) for c in panel] + [cot]
        cot_runs = [v.mean() for v in cot_runs if v is not None]
        if cot_runs:
            out.append(f"* CoT across the four runs on these questions: {', '.join(pct(x) for x in cot_runs)}")
    else:
        out.append("ctl_formatcot_drop_mistral-7b: no results yet.")

    out.append("\n### Worker-free check\n")
    rows = []
    for cell in DROP_CELLS:
        path = os.path.join(root, "_worker_free", cell, "worker_free_report.json")
        if not os.path.exists(path):
            rows.append([cell, "not run", "", "", "", ""])
            continue
        rep = load(path)
        designs = [d for d in rep["designs"] if d["generation"] != "initial"]
        seeds = [d for d in rep["designs"] if d["generation"] == "initial"]
        scoring = [d for d in designs if (d["worker_free_test"] or 0) > 0]
        sel = next((d for d in designs if d["selected"]), None)
        rows.append([cell, f"{sum((d['worker_free_test'] or 0) > 0 for d in seeds)}/{len(seeds)}",
                     f"{len(scoring)}/{len(designs)}",
                     ", ".join(f"g{d['generation']} {pct(d['worker_free_test'])} ({d['worker_free_answered']} q)"
                               for d in sorted(scoring, key=lambda d: -(d['worker_free_test'] or 0))[:4]) or "-",
                     "-" if sel is None else f"{pct(sel['worker_free_test'])} ({sel['worker_free_answered']} q)",
                     f"{sum(1 for d in rep['designs'] if d['worker_free_error'])}"])
    out.append(table(["Cell", "Seeds > 0 (must be 0)", "Designs > 0", "Largest worker-free scores",
                      "Selected design, worker-free", "Failed runs"], rows))
    return "\n".join(out)


# ---------------------------------------------------------------------------
# B
# ---------------------------------------------------------------------------

def check_b(root: str) -> str:
    out = ["## B. MGSM, Qwen3-30B-A3B reasoning natively\n"]
    native = Cell(root, "ctl_native_seeds_qwen3-30b-a3b")
    json_cells = [Cell(root, os.path.basename(p)) for p in sorted(glob.glob(os.path.join(root, "pmg_*_a")))]
    json_cells = [c for c in json_cells if c.evaluated]
    cache = os.path.join(root, "_seed_cache", "Qwen_Qwen3-30B-A3B__mgsm__valid128__shuffle0__rep1__None.json")
    json_valid = load(cache) if os.path.exists(cache) else {}
    base_native = os.path.join(root, "ctl_native_cot_qwen3-30b-a3b", "cot_baseline.json")
    base_json = os.path.join(root, "s05_cot_qwen3-30b-a3b", "cot_baseline.json")
    if os.path.exists(base_native):
        bn, bj = load(base_native), load(base_json)
        out.append(f"CoT baseline, 128 x 5 validation: native {pct(bn['accuracy'])} {bn.get('fitness', '')}, "
                   f"JSON-forced {pct(bj['accuracy'])} {bj.get('fitness', '')}.\n")
    if not native.archive:
        out.append("ctl_native_seeds_qwen3-30b-a3b: no results yet.")
        return "\n".join(out)
    debate_json = pooled_seed(json_cells, DEBATE)
    rows = []
    for i, e in enumerate(native.archive):
        name = e["name"]
        r = e.get("resource") or {}
        tr = (native.evaluated[i].get("test_resource") or {}) if i < len(native.evaluated) else {}
        vec, ref = native.test(i), pooled_seed(json_cells, name)
        n_test = len(vec) if vec is not None else 0
        rows.append([
            name, pct(json_valid.get(name, {}).get("raw_median_accuracy")), pct(e.get("raw_median_accuracy")),
            pct(None if ref is None else ref.mean()), pct(None if vec is None else vec.mean()),
            ci(paired(vec, ref)) if vec is not None and ref is not None else "-",
            ci(paired(vec, debate_json)) if vec is not None and debate_json is not None else "-",
            f"{r.get('calls_per_question', 0):.1f}",
            f"{(tr.get('completion_tokens', 0) / n_test) if n_test else 0:,.0f}",
            f"{tr.get('n_truncated', r.get('truncated_calls', 0))}",
        ])
    out.append(f"JSON-forced test scores are pooled per question over the {len(json_cells)} MGSM panel cells "
               f"(each re-ran the seeds on the same 800 questions).\n")
    out.append(table(["Agent", "Val JSON", "Val native", "Test JSON (pooled)", "Test native",
                      "Native vs JSON [95% CI]", "vs JSON LLM Debate [95% CI]", "Calls/q",
                      "Completion tokens/q (test)", "Truncated (test)"], rows))
    cot_n, deb_n = native.test_of(COT), native.test_of(DEBATE)
    if cot_n is not None and deb_n is not None:
        out.append(f"\n* Native Debate vs native CoT: {ci(paired(deb_n, cot_n))}")
    best = [(native.test(i).mean(), e["name"]) for i, e in enumerate(native.archive) if native.test(i) is not None]
    if best:
        out.append(f"* Best native agent on test: {max(best)[1]} {pct(max(best)[0])}")
    return "\n".join(out)


# ---------------------------------------------------------------------------
# C
# ---------------------------------------------------------------------------

def search_row(c: Cell, label: str, pooled: Dict[str, np.ndarray]) -> List[str]:
    gens = c.generated()
    if not gens:
        return [label] + ["-"] * 11
    sel = c.selected()
    best_val = c.archive[sel]["raw_median_accuracy"]
    tied = [i for i in gens if c.archive[i]["raw_median_accuracy"] == best_val]
    seed_mean = np.mean([c.test(i).mean() for i, e in enumerate(c.archive)
                         if e.get("generation") == "initial" and c.test(i) is not None])
    tested = [i for i in gens if c.test(i) is not None]
    t = c.test(sel)
    # A resumed search keeps its earlier parts' summaries as part<n>_budget_summary.json.
    budgets = [load(p) for p in sorted(glob.glob(os.path.join(c.dir, c.cell, "*budget_summary.json")))]
    attempts = sum(b.get("attempts", 0) for b in budgets) if budgets else None
    same_cell = {n: c.test_of(n) for n in (DEBATE, SC)}
    return [
        label, f"{len(gens)} ({attempts})", f"{pct(best_val)} (g{c.archive[sel]['generation']}{', ' + str(len(tied)) + '-way tie' if len(tied) > 1 else ''})",
        pct(None if t is None else t.mean()),
        ci(paired(t, same_cell[DEBATE])) if t is not None and same_cell[DEBATE] is not None else "-",
        ci(paired(t, pooled[DEBATE])) if t is not None else "-",
        ci(paired(t, pooled[SC])) if t is not None else "-",
        f"{sum(c.test(i).mean() >= seed_mean for i in tested)}/{len(tested)}",
        f"{np.mean([c.archive[i]['resource']['calls_per_question'] for i in gens]):.1f}",
        f"{sum(c.archive[i]['raw_median_accuracy'] < 0.5 for i in gens)}/{len(gens)}",
        f"{sum(answer_first(c.archive[i]['code']) for i in gens)}/{len(gens)}",
        f"{sum(c.archive[i]['raw_median_accuracy'] > max(e['raw_median_accuracy'] for e in c.archive if e.get('generation') == 'initial') for i in gens)}",
    ]


def check_c(root: str) -> str:
    out = ["## C. MGSM, blind stock-format designer (Qwen3.5-35B-A3B for Qwen3-30B-A3B)\n"]
    stock, informed = Cell(root, "pmg_qwen3.5-35b-a3b_stock"), Cell(root, "pmg_qwen3.5-35b-a3b_a")
    if not stock.archive:
        out.append("pmg_qwen3.5-35b-a3b_stock: no results yet.")
        return "\n".join(out)
    json_cells = [Cell(root, os.path.basename(p)) for p in sorted(glob.glob(os.path.join(root, "pmg_*_a")))]
    json_cells = [c for c in json_cells if c.evaluated]
    pooled = {n: pooled_seed(json_cells, n) for n in (DEBATE, SC)}
    out.append(f"Seeds pooled per question over the {len(json_cells)} informed MGSM panel cells: "
               f"LLM Debate {pct(pooled[DEBATE].mean())}, Self-Consistency {pct(pooled[SC].mean())}.\n")
    rows = [search_row(informed, "Informed, strict schema (panel, batch 8)", pooled),
            search_row(stock, "Blind, stock format (batch 15)", pooled)]
    out.append(table(["Designer prompt", "Gens (attempts)", "Best validation (gen)", "Its test",
                      "vs Debate, same cell", "vs Debate, pooled", "vs SC, pooled", "Designs >= seed mean (test)",
                      "Calls/q (mean)", "Below 50% val", "Answer-first", "Above best seed (val)"], rows))
    gens = [i for i in stock.generated() if stock.test(i) is not None]
    if gens and pooled[DEBATE] is not None:
        sig_above = [stock.archive[i]["generation"] for i in gens if paired(stock.test(i), pooled[DEBATE])[1] > 0]
        sig_below = [i for i in gens if paired(stock.test(i), pooled[DEBATE])[2] < 0]
        out.append(f"\n* Stock-format designs significantly above pooled Debate on test: {len(sig_above)} of {len(gens)}"
                   f"{' (gens ' + ', '.join(map(str, sig_above)) + ')' if sig_above else ''}; significantly below: {len(sig_below)}")
        best_test = max(gens, key=lambda i: stock.test(i).mean())
        out.append(f"* Upper bound (best stock design picked on test, a cheat): g{stock.archive[best_test]['generation']} "
                   f"{pct(stock.test(best_test).mean())}, vs pooled Debate {ci(paired(stock.test(best_test), pooled[DEBATE]))}")
    budget = os.path.join(stock.dir, stock.cell, "budget_summary.json")
    if os.path.exists(budget):
        out.append(f"* Failure histogram (stock format): {load(budget).get('failure_histogram')}")
    return "\n".join(out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--results_root", default=os.path.join(ROOT, "experiments", "results"))
    parser.add_argument("--only", choices=["a", "b", "c"], default=None)
    args = parser.parse_args()
    for key, fn in (("a", check_a), ("b", check_b), ("c", check_c)):
        if args.only in (None, key):
            print(fn(args.results_root))
            print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
