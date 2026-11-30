"""Report for the designer x worker crossover (experimental_plan_copilot_crossover.md).

    python experiments/local/crossover_report.py screen            # saturation rule, validation only
    python experiments/local/crossover_report.py report [--json out.json]

Selection is by validation only (best validation, earliest generation on ties). Test
differences are paired bootstraps: over questions on DROP-hard, clustered by task on
ARC-hard (passes averaged within a task first). Cells still running show as pending, so
both commands can run at any point.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
from typing import Dict, List, Optional, Sequence

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)

from experiments.local.replication_report import Cell, pct, table  # noqa: E402

DEFAULT_RESULTS_ROOT = os.environ.get("ADAS_COPILOT_RESULTS_ROOT",
                                      os.path.join(REPO_ROOT, "experiments", "results_copilot"))
HAIKU, SONNET, LUNA = "claude-haiku-5.5", "claude-sonnet-5.5", "gpt-6-luna"
SHORT = {HAIKU: "Haiku", SONNET: "Sonnet", LUNA: "Luna"}
REPLICATES = ("a", "b")
N_BOOT, BOOT_SEED = 10_000, 0
COT, SC = "Chain-of-Thought", "Self-Consistency with Chain-of-Thought"
FORMAT_COT = "Chain-of-Thought, minimal answer format"
ARC_CONTROLS = ("Direct-Grid CoT", "Bare Direct Grid", "Format-Explicit Code CoT")
FORMAT_CUE = re.compile(r"digit|verbatim|normali[sz]|shortest|only the (final )?(short )?answer|"
                        r"exact (wording|span|text)|single number|no units|minimal form", re.I)

# The saturation rule fixed in the plan, per dataset: (CoT floor, ceiling for the best fixed agent).
RULE = {"drop": (0.25, 0.85), "arc": (0.10, 0.85)}
# Workers, and the designers searched for each (Amendment 2: GPT-6 Luna replaces Claude
# Haiku 5.5 as the weaker worker; Haiku stays a designer).
DATASETS = {
    "drop": {"tag": "drophard", "prefix": "cpx_d", "n_tasks": None,
             "designers": {LUNA: (SONNET, HAIKU, LUNA), SONNET: (HAIKU, SONNET)}},
    "arc": {"tag": "archard", "prefix": "cpx_a", "n_tasks": 71,
            "designers": {LUNA: (SONNET, HAIKU, LUNA)}},
}
WEAK = LUNA


def load(path: str):
    if not os.path.exists(path):
        return None
    try:
        with open(path) as handle:
            return json.load(handle)
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def units(vec: Optional[Sequence[float]], n_tasks: Optional[int]) -> Optional[np.ndarray]:
    """Per-question scores (DROP), or per-task means over passes (ARC)."""
    if vec is None:
        return None
    arr = np.asarray(vec, float)
    if not n_tasks:
        return arr
    if len(arr) % n_tasks:
        return None
    return arr.reshape(-1, n_tasks).mean(axis=0)


def boot(diff: np.ndarray) -> dict:
    rng = np.random.default_rng(BOOT_SEED)
    means = diff[rng.integers(0, len(diff), size=(N_BOOT, len(diff)))].mean(axis=1)
    return {"delta": float(diff.mean()), "low": float(np.percentile(means, 2.5)),
            "high": float(np.percentile(means, 97.5))}


def delta(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> Optional[dict]:
    if a is None or b is None or len(a) != len(b):
        return None
    return boot(a - b)


def fmt(d: Optional[dict]) -> str:
    if not d:
        return "-"
    return f"{100 * d['delta']:+.1f} [{100 * d['low']:+.1f}, {100 * d['high']:+.1f}]"


def mean(vec: Optional[np.ndarray]) -> Optional[float]:
    return None if vec is None else float(np.mean(vec))


# ---------------------------------------------------------------------------
# Screen
# ---------------------------------------------------------------------------

def validation_agents(root: str, dataset: str, worker: str) -> Dict[str, dict]:
    """Every fixed agent's validation score for one worker on one hard split."""
    tag = DATASETS[dataset]["tag"]
    agents: Dict[str, dict] = {}
    sources = [f"cpx_{dataset[0]}seeds_{tag}_{worker}"]
    if dataset == "arc":
        sources.append(f"cpx_actrl_{tag}_{worker}")
    for cell in sources:
        for entry in load(os.path.join(root, cell, f"{cell}_run_archive.json")) or []:
            if "raw_median_accuracy" in entry:
                res = entry.get("resource") or {}
                agents[entry["name"]] = {"accuracy": entry["raw_median_accuracy"],
                                         "calls": res.get("calls_per_question"),
                                         "credits": res.get("credits_per_question")}
    if dataset == "drop":
        cell = f"cpx_dvalctrl_{tag}_{worker}"
        for entry in load(os.path.join(root, cell, f"{cell}_run_archive_evaluate.json")) or []:
            if entry.get("test_per_question"):
                res = entry.get("test_resource") or entry.get("resource") or {}
                agents[entry["name"] + " (5 passes)"] = {"accuracy": float(np.mean(entry["test_per_question"])),
                                                        "calls": res.get("calls_per_question"),
                                                        "credits": res.get("credits_per_question")}
    return agents


def screen(root: str) -> List[dict]:
    rows = []
    for dataset, spec in DATASETS.items():
        floor, ceiling = RULE[dataset]
        for worker in spec["designers"]:
            base = load(os.path.join(root, f"cpx_baseline_cot_{spec['tag']}_{worker}", "cot_baseline.json"))
            agents = validation_agents(root, dataset, worker)
            best = max(agents.items(), key=lambda kv: kv[1]["accuracy"]) if agents else None
            cot = base["accuracy"] if base else None
            verdict = None
            if cot is not None and best is not None:
                verdict = "unsaturated" if (cot >= floor and best[1]["accuracy"] <= ceiling) else "saturated"
            rows.append({"dataset": dataset, "worker": worker, "cot": cot, "agents": agents,
                         "best": best[0] if best else None, "best_accuracy": best[1]["accuracy"] if best else None,
                         "verdict": verdict})
    return rows


def cmd_screen(args) -> int:
    rows = screen(args.results_root)
    for row in rows:
        print(f"\n### {row['dataset']}-hard, {row['worker']}: CoT baseline {pct(row['cot'])}, "
              f"best fixed agent {row['best']} {pct(row['best_accuracy'])} -> {row['verdict'] or 'pending'}")
        print(table(["Agent", "Validation", "Calls/q", "Credits/q"],
                    [[name, pct(a["accuracy"]), a["calls"] if a["calls"] is not None else "-",
                      f"{a['credits']:.3f}" if a["credits"] is not None else "-"]
                     for name, a in sorted(row["agents"].items(), key=lambda kv: -kv[1]["accuracy"])]))
    if args.json:
        with open(args.json, "w") as handle:
            json.dump(rows, handle, indent=1)
    return 0


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def search_id(dataset: str, designer: str, worker: str, rep: str) -> str:
    return f"{DATASETS[dataset]['prefix']}_{designer}_for_{worker}_{rep}"


def references(root: str, dataset: str, worker: str, n_tasks: Optional[int]) -> dict:
    """CoT and the format control on test, from the reference cell and its re-run."""
    tag = DATASETS[dataset]["tag"]
    prefix = "cpx_dref" if dataset == "drop" else "cpx_aref"
    if dataset == "drop":
        control = FORMAT_COT
    else:
        # The ARC control the plan compares against: the one best on validation.
        val = validation_agents(root, dataset, worker)
        scored = [(val[c]["accuracy"], c) for c in ARC_CONTROLS if c in val]
        control = max(scored)[1] if scored else "Format-Explicit Code CoT"
    out = {"control_name": control}
    for suffix in ("", "_rerun"):
        cell = Cell(root, f"{prefix}_{tag}_{worker}{suffix}")
        out[f"cot{suffix}"] = units(cell.test_vector(name=COT), n_tasks)
        out[f"control{suffix}"] = units(cell.test_vector(name=control), n_tasks)
    if out.get("control") is not None and out.get("control_rerun") is not None:
        out["control_pooled"] = 0.5 * (out["control"] + out["control_rerun"])
    else:
        out["control_pooled"] = out.get("control") if out.get("control") is not None else out.get("control_rerun")
    return out


def summarize(cell: Cell, refs: dict, n_tasks: Optional[int]) -> dict:
    out = {"cell": cell.id, "done": cell.done, "generations": len(cell.generated),
           "credits": round(cell.credits(), 1)}
    vals = [e.get("raw_median_accuracy", 0.0) for e in cell.generated]
    seeds = {e["name"]: e.get("raw_median_accuracy", 0.0) for e in cell.seeds if "raw_median_accuracy" in e}
    if vals:
        out.update(best_validation=max(vals), median_validation=statistics.median(vals),
                   above_best_seed=sum(v > max(seeds.values()) for v in vals) if seeds else None,
                   format_cue=sum(bool(FORMAT_CUE.search(e.get("code", ""))) for e in cell.generated))
    meta = [e for e in cell.ledger if e.get("role") == "meta"]
    out["designer_credits"] = round(sum(float(e.get("credits_charged") or 0.0) for e in meta), 1)
    index = cell.selected_index()
    if index is None:
        return out
    selected = cell.archive[index]
    out.update(selected_name=selected.get("name"), selected_generation=selected.get("generation"),
               selected_validation=selected.get("raw_median_accuracy"))
    vec = units(cell.test_vector(index=index), n_tasks)
    if vec is None:
        return out
    best_seed = max(seeds, key=seeds.get) if seeds else None
    best_seed_vec = units(cell.test_vector(name=best_seed), n_tasks) if best_seed else None
    # Cost on test: credits and worker calls per scored question (ARC: per task run).
    tested = cell.evaluated[index] if index < len(cell.evaluated) else {}
    res = tested.get("test_resource") or {}
    n_runs = len(tested.get("test_per_question") or []) or 1
    out.update(selected_test=mean(vec), best_seed=best_seed, best_seed_test=mean(best_seed_vec),
               calls_per_question=res["n_calls"] / n_runs if "n_calls" in res else None,
               credits_per_question=res["credits"] / n_runs if "credits" in res else None,
               vs_best_seed=delta(vec, best_seed_vec), vs_sc=delta(vec, units(cell.test_vector(name=SC), n_tasks)),
               vs_control=delta(vec, refs.get("control_pooled")),
               vs_control_run1=delta(vec, refs.get("control")),
               vs_control_run2=delta(vec, refs.get("control_rerun")))
    out["_vector"] = vec
    return out


def contrast(vectors: Dict[tuple, Optional[np.ndarray]], weights: Dict[tuple, float]) -> Optional[dict]:
    """A weighted sum of per-unit vectors (all on the same test units), bootstrapped."""
    if any(vectors.get(k) is None for k in weights):
        return None
    diff = sum(w * vectors[k] for k, w in weights.items())
    return boot(diff)


def report(root: str) -> dict:
    out: dict = {}
    md: List[str] = []
    for dataset, spec in DATASETS.items():
        n_tasks = spec["n_tasks"]
        section = {"references": {}, "searches": [], "comparisons": []}
        md.append(f"## {dataset.upper()}-hard")
        ref_rows = []
        refs_by_worker = {}
        for worker in spec["designers"]:
            refs = references(root, dataset, worker, n_tasks)
            refs_by_worker[worker] = refs
            spread = delta(refs.get("control"), refs.get("control_rerun"))
            section["references"][worker] = {"control": refs["control_name"], "cot": mean(refs.get("cot")),
                                             "cot_rerun": mean(refs.get("cot_rerun")),
                                             "control_test": mean(refs.get("control")),
                                             "control_rerun": mean(refs.get("control_rerun")),
                                             "rerun_spread": spread}
            ref_rows.append([SHORT[worker], refs["control_name"], pct(mean(refs.get("cot"))),
                             pct(mean(refs.get("cot_rerun"))), pct(mean(refs.get("control"))),
                             pct(mean(refs.get("control_rerun"))), fmt(spread)])
        md.append("\nReference agents on test (two runs each):\n")
        md.append(table(["Worker", "Control", "CoT", "CoT re-run", "Control", "Control re-run",
                         "Control re-run minus run [95% CI]"], ref_rows))

        selected: Dict[tuple, Optional[np.ndarray]] = {}
        rows = []
        for worker, designers in spec["designers"].items():
            for designer in designers:
                for rep in REPLICATES:
                    s = summarize(Cell(root, search_id(dataset, designer, worker, rep)), refs_by_worker[worker], n_tasks)
                    s.update(designer=designer, worker=worker, replicate=rep)
                    selected[(designer, worker, rep)] = s.pop("_vector", None)
                    section["searches"].append(s)
                    rows.append([SHORT[designer], SHORT[worker], rep,
                                 f"{s['generations']}", f"{s.get('selected_name') or '-'} ({s.get('selected_generation', '-')})",
                                 pct(s.get("best_validation")), pct(s.get("median_validation")),
                                 str(s.get("above_best_seed", "-")), pct(s.get("selected_test")),
                                 fmt(s.get("vs_best_seed")), fmt(s.get("vs_control")),
                                 f"{s['credits_per_question']:.3f}" if s.get("credits_per_question") is not None else "-",
                                 f"{s['credits']:.0f}", "done" if s["done"] else "pending"])
        md.append("\nSearches (selected = best validation, earliest generation on ties; vs control uses the "
                  "pooled mean of both reference runs):\n")
        md.append(table(["Designer", "Worker", "Rep", "Designs", "Selected (gen)", "Best val", "Median val",
                         "Above best seed", "Test", "vs best seed [95% CI]", "vs pooled control [95% CI]",
                         "Credits/q", "Credits", "State"], rows))

        # Designer comparisons within a worker, replicate by replicate.
        comp_rows = []
        for worker, designers in spec["designers"].items():
            for i, d1 in enumerate(designers):
                for d2 in designers[i + 1:]:
                    for rep in REPLICATES:
                        d = delta(selected.get((d1, worker, rep)), selected.get((d2, worker, rep)))
                        section["comparisons"].append({"worker": worker, "a": d1, "b": d2, "replicate": rep, "delta": d})
                        comp_rows.append([SHORT[worker], f"{SHORT[d1]} minus {SHORT[d2]}", rep, fmt(d)])
                    pooled = contrast(selected, {(d1, worker, "a"): 0.5, (d1, worker, "b"): 0.5,
                                                 (d2, worker, "a"): -0.5, (d2, worker, "b"): -0.5})
                    section["comparisons"].append({"worker": worker, "a": d1, "b": d2, "replicate": "mean", "delta": pooled})
                    comp_rows.append([SHORT[worker], f"{SHORT[d1]} minus {SHORT[d2]}", "mean of a, b", fmt(pooled)])
        md.append("\nDesigners compared on the same worker (selected designs, test; CIs resample test units "
                  "for the n=2 realized runs and do not include run-to-run search variance):\n")
        md.append(table(["Worker", "Designer contrast", "Replicate", "Difference [95% CI]"], comp_rows))

        if SONNET in spec["designers"]:
            # The 2 x 2: designer {Haiku, Sonnet} x worker {Luna, Sonnet}, replicates averaged.
            signs = {(SONNET, WEAK): (1, -1, -1), (HAIKU, WEAK): (-1, -1, 1),
                     (SONNET, SONNET): (1, 1, 1), (HAIKU, SONNET): (-1, 1, -1)}
            effects = {}
            for name, pos, scale in (("designer effect (Sonnet minus Haiku designing)", 0, 0.25),
                                     ("worker effect (Sonnet minus Luna working)", 1, 0.25),
                                     ("interaction (designer effect on Sonnet minus on Luna)", 2, 0.5)):
                weights = {(d, wk, rep): scale * sg[pos] for (d, wk), sg in signs.items() for rep in REPLICATES}
                effects[name] = contrast(selected, weights)
            section["crossover"] = effects
            md.append("\nCrossover, Haiku and Sonnet designing for Luna and for Sonnet (replicates averaged; "
                      "CIs resample test questions only, not search runs):\n")
            md.append(table(["Effect", "Estimate [95% CI]"], [[k, fmt(v)] for k, v in effects.items()]))

        random_cell = Cell(root, f"cpx_{dataset[0]}random_{spec['tag']}_{WEAK}")
        r = summarize(random_cell, refs_by_worker[WEAK], n_tasks)
        r_vec = r.pop("_vector", None)
        section["random"] = r
        rr = [[pct(r.get("best_validation")), str(r.get("above_best_seed", "-")), pct(r.get("selected_test")),
               fmt(r.get("vs_best_seed")), fmt(r.get("vs_control"))]]
        for designer in spec["designers"][WEAK]:
            for rep in REPLICATES:
                d = delta(selected.get((designer, WEAK, rep)), r_vec)
                section.setdefault("designer_vs_random", []).append({"designer": designer, "replicate": rep, "delta": d})
        md.append("\nRandom recombination of the seeds, no designer, GPT-6 Luna worker:\n")
        md.append(table(["Best val", "Above best seed", "Test", "vs best seed [95% CI]", "vs control [95% CI]"], rr))
        md.append("\nEach GPT-6 Luna-worker search's selected design minus random recombination's:\n")
        md.append(table(["Designer", "Rep", "Difference [95% CI]"],
                        [[SHORT[x["designer"]], x["replicate"], fmt(x["delta"])]
                         for x in section.get("designer_vs_random", [])]))
        md.append("")
        out[dataset] = section
    out["markdown"] = "\n".join(md)
    return out


def cmd_report(args) -> int:
    result = report(args.results_root)
    print(result["markdown"])
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w") as handle:
            json.dump(result, handle, indent=1, default=str)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results_root", default=DEFAULT_RESULTS_ROOT)
    sub = parser.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("screen")
    s.add_argument("--json", default=None)
    r = sub.add_parser("report")
    r.add_argument("--json", default=None)
    args = parser.parse_args()
    return {"screen": cmd_screen, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
