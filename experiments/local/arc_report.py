"""ARC study tables and the pre-registered decisions (experimental_plan_copilot_arc.md).

    python experiments/local/arc_report.py screen            # A1 table and the rule's pick
    python experiments/local/arc_report.py screen --write    # also fill selection_arc
    python experiments/local/arc_report.py report            # A2/A3 tables -> markdown + json

Every interval is a paired bootstrap over tasks: a run vector is laid out
passes x tasks (pass-major), so each task's passes are averaged first and the
tasks are resampled (10,000 resamples, fixed seed).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from typing import Dict, List, Optional

import numpy as np
import yaml

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_RESULTS_ROOT = os.path.join(REPO_ROOT, "experiments", "results_copilot")
CELLS_PATH = os.path.join(REPO_ROOT, "experiments", "config", "copilot_cells.yaml")
WORKERS = ("claude-haiku-5.5", "gpt-6-luna", "gpt-5.6-luna")
DESIGNERS = ("claude-haiku-5.5", "gpt-6-luna")
MODES = ("seq", "batch3")
REPLICATES = ("a", "b")
COT_RANGE = (0.10, 0.85)
ONE_CALL_CEILING = 0.90
ONE_CALL = ("Chain-of-Thought", "Direct-Grid CoT", "Bare Direct Grid", "Format-Explicit Code CoT")
MULTI_CALL = ("Self-Consistency with Chain-of-Thought", "Self-Refine (Reflexion)", "LLM Debate",
              "Quality-Diversity")
# Frozen tie order for the comparator: stock seeds first, then the controls.
AGENT_ORDER = ("Chain-of-Thought",) + MULTI_CALL + ONE_CALL[1:]
N_BOOT, BOOT_SEED = 10000, 0


def load(path: str):
    if not os.path.exists(path):
        return None
    with open(path) as handle:
        return json.load(handle)


def ledger_credits(results_root: str, cell: str) -> float:
    path = os.path.join(results_root, cell, "copilot_ledger.jsonl")
    if not os.path.exists(path):
        return 0.0
    total = 0.0
    with open(path) as handle:
        for line in handle:
            try:
                total += float(json.loads(line).get("credits_charged") or 0.0)
            except ValueError:
                continue
    return total


def ledger_stats(results_root: str, cell: str) -> dict:
    path = os.path.join(results_root, cell, "copilot_ledger.jsonl")
    out = {"calls": 0, "credits": 0.0, "errors": 0, "non_user": 0, "truncated": 0, "worker_calls": 0,
           "worker_credits": 0.0, "meta_credits": 0.0, "first": None, "last": None}
    if not os.path.exists(path):
        return out
    with open(path) as handle:
        for line in handle:
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            out["calls"] += 1
            credits = float(entry.get("credits_charged") or 0.0)
            out["credits"] += credits
            out["errors"] += bool(entry.get("error"))
            out["non_user"] += any(i != "user" for i in entry.get("initiators") or [])
            out["truncated"] += "length" in (entry.get("finish_reasons") or [])
            if entry.get("role") == "worker":
                out["worker_calls"] += 1
                out["worker_credits"] += credits
            elif entry.get("role") == "meta":
                out["meta_credits"] += credits
            t = entry.get("t")
            if t:
                out["first"] = t if out["first"] is None else min(out["first"], t)
                out["last"] = t if out["last"] is None else max(out["last"], t)
    return out


def task_means(vec, n_tasks: int) -> Optional[np.ndarray]:
    if vec is None:
        return None
    arr = np.asarray(vec, float)
    if n_tasks <= 0 or len(arr) % n_tasks:
        return None
    return arr.reshape(-1, n_tasks).mean(axis=0)


def clustered_delta(a, b, n_tasks: int) -> Optional[dict]:
    ta, tb = task_means(a, n_tasks), task_means(b, n_tasks)
    if ta is None or tb is None or len(ta) != len(tb):
        return None
    diff = ta - tb
    rng = np.random.default_rng(BOOT_SEED)
    boots = diff[rng.integers(0, len(diff), size=(N_BOOT, len(diff)))].mean(axis=1)
    return {"delta": float(diff.mean()), "low": float(np.percentile(boots, 2.5)),
            "high": float(np.percentile(boots, 97.5))}


def pct(x: Optional[float]) -> str:
    return "-" if x is None else f"{100 * x:.1f}%"


def fmt_delta(d: Optional[dict]) -> str:
    if not d:
        return "-"
    return f"{100 * d['delta']:+.1f} [{100 * d['low']:+.1f}, {100 * d['high']:+.1f}]"


def table(headers: List[str], rows: List[List[str]]) -> str:
    widths = [max(len(str(h)), *(len(str(r[i])) for r in rows)) if rows else len(str(h))
              for i, h in enumerate(headers)]
    line = lambda cells: "| " + " | ".join(str(c).ljust(w) for c, w in zip(cells, widths)) + " |"
    out = [line(headers), "|" + "|".join("-" * (w + 2) for w in widths) + "|"]
    return "\n".join(out + [line(r) for r in rows])


# ---------------------------------------------------------------------------
# A1 screen
# ---------------------------------------------------------------------------

def screen_rows(results_root: str) -> List[dict]:
    rows = []
    for worker in WORKERS:
        seeds = load(os.path.join(results_root, f"cpa_seeds_arc_{worker}", f"cpa_seeds_arc_{worker}_run_archive.json"))
        ctrl = load(os.path.join(results_root, f"cpa_ctrl_arc_{worker}", f"cpa_ctrl_arc_{worker}_run_archive.json"))
        cot = load(os.path.join(results_root, f"cp1_baseline_cot_arc_{worker}", "cot_baseline.json"))
        agents = {}
        for entry in (seeds or []) + (ctrl or []):
            if "raw_median_accuracy" in entry:
                res = entry.get("resource") or {}
                agents[entry["name"]] = {
                    "accuracy": entry["raw_median_accuracy"],
                    "calls_per_run": res.get("calls_per_question"),
                    "credits_per_run": res.get("credits_per_question"),
                    "credits": res.get("credits"),
                    "truncated": res.get("truncated_calls"),
                    "kinds": res.get("answer_kinds"),
                }
        cells = [f"cpa_seeds_arc_{worker}", f"cpa_ctrl_arc_{worker}", f"cp1_baseline_cot_arc_{worker}"]
        stats = [ledger_stats(results_root, c) for c in cells]
        rows.append({
            "worker": worker,
            "cot": cot["accuracy"] if cot else None,
            "agents": agents,
            "complete": cot is not None and all(n in agents for n in ONE_CALL + MULTI_CALL),
            "credits": sum(s["credits"] for s in stats),
            "seed_credits": sum((agents.get(n) or {}).get("credits") or 0.0 for n in ONE_CALL[:1] + MULTI_CALL),
            "calls": sum(s["calls"] for s in stats),
            "truncated": sum(s["truncated"] for s in stats),
            "errors": sum(s["errors"] for s in stats),
            "non_user": sum(s["non_user"] for s in stats),
        })
    return rows


def apply_rule(rows: List[dict]) -> dict:
    """The selection rule fixed in the plan before the screen ran."""
    out = {"eligible": [], "considered": []}
    for row in rows:
        if not row["complete"]:
            out["considered"].append({"worker": row["worker"], "status": "incomplete"})
            continue
        acc = {n: row["agents"][n]["accuracy"] for n in ONE_CALL + MULTI_CALL}
        acc["Chain-of-Thought"] = row["cot"]  # the production 5-pass CoT baseline
        best_one = max(acc[n] for n in ONE_CALL)
        best_multi = max(acc[n] for n in MULTI_CALL)
        record = {"worker": row["worker"], "cot": row["cot"], "best_one_call": best_one,
                  "best_multi_call": best_multi, "gain": best_multi - best_one,
                  "seed_credits": row["seed_credits"],
                  "eligible": COT_RANGE[0] <= row["cot"] <= COT_RANGE[1] and best_one < ONE_CALL_CEILING}
        out["considered"].append(record)
        if record["eligible"]:
            out["eligible"].append(record)
    if not out["eligible"]:
        out["pick"] = None
        return out
    order = {w: i for i, w in enumerate(WORKERS)}
    pick = sorted(out["eligible"], key=lambda r: (-round(r["gain"], 9), r["seed_credits"], order[r["worker"]]))[0]
    out["pick"] = pick["worker"]
    row = next(r for r in rows if r["worker"] == pick["worker"])
    candidates = [(n, row["agents"][n]["accuracy"], row["agents"][n].get("credits") or 0.0)
                  for n in AGENT_ORDER if n in row["agents"]]
    out["comparator"] = sorted(candidates, key=lambda c: (-round(c[1], 9), c[2], AGENT_ORDER.index(c[0])))[0][0]
    out["transfer_workers"] = [w for w in WORKERS if w != pick["worker"]]
    return out


def write_selection(decision: dict) -> None:
    with open(CELLS_PATH) as handle:
        text = handle.read()
    block = ("selection_arc:\n"
             f"  worker: {decision['pick']}\n"
             f"  transfer_workers: [{', '.join(decision['transfer_workers'])}]\n"
             f"  comparator: \"{decision['comparator']}\"\n")
    new, n = re.subn(r"selection_arc:\n(?:  .*\n)+", block, text, count=1)
    if n != 1:
        raise SystemExit("selection_arc block not found in copilot_cells.yaml")
    with open(CELLS_PATH, "w") as handle:
        handle.write(new)
    yaml.safe_load(new)


def cmd_screen(args) -> int:
    rows = screen_rows(args.results_root)
    names = list(ONE_CALL) + list(MULTI_CALL)
    headers = ["Worker", "CoT (5-pass baseline)"] + names + ["Credits", "Truncated calls"]
    body = []
    for row in rows:
        cells = [row["worker"], pct(row["cot"])]
        for name in names:
            agent = row["agents"].get(name)
            cells.append("-" if not agent else
                         f"{pct(agent['accuracy'])} ({agent['calls_per_run'] or 0:.1f} calls, "
                         f"{agent['credits_per_run'] or 0:.3f} cr)")
        cells += [f"{row['credits']:.1f}", str(row["truncated"])]
        body.append(cells)
    print(table(headers, body))
    decision = apply_rule(rows)
    print("\nRule (validation only): CoT in [10%, 85%], best one-call agent < 90%; rank by best multi-call")
    print("seed minus best one-call agent; ties to lower seed credits, then the fixed worker order.\n")
    for record in decision["considered"]:
        if record.get("status") == "incomplete":
            print(f"  {record['worker']}: screen incomplete")
            continue
        print(f"  {record['worker']}: CoT {pct(record['cot'])}, best one-call {pct(record['best_one_call'])}, "
              f"best multi-call {pct(record['best_multi_call'])}, gain {100 * record['gain']:+.1f}, "
              f"{'eligible' if record['eligible'] else 'not eligible'}")
    print(f"\npick: {decision.get('pick')}; comparator: {decision.get('comparator')}; "
          f"transfer: {decision.get('transfer_workers')}")
    out_dir = os.path.join(args.results_root, "_analysis", "arc")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "screen.json"), "w") as handle:
        json.dump({"rows": rows, "decision": decision}, handle, indent=2)
    if args.write:
        if not decision.get("pick"):
            print("no eligible worker: the plan stops after the screen; selection_arc left unset")
            return 3
        write_selection(decision)
        print(f"selection_arc written to {CELLS_PATH}")
    return 0


# ---------------------------------------------------------------------------
# A2/A3 report
# ---------------------------------------------------------------------------

class Cell:
    def __init__(self, results_root: str, cell_id: str):
        self.id = cell_id
        base = os.path.join(results_root, cell_id)
        self.archive = load(os.path.join(base, f"{cell_id}_run_archive.json")) or []
        self.evaluated = load(os.path.join(base, f"{cell_id}_run_archive_evaluate.json")) or []
        self.budget = load(os.path.join(base, cell_id, "budget_summary.json")) or {}
        self.done = os.path.exists(os.path.join(base, ".cell_done.json"))
        self.stats = ledger_stats(results_root, cell_id)

    @property
    def generated(self) -> List[dict]:
        return [e for e in self.archive if isinstance(e.get("generation"), int)]

    def selected_index(self) -> Optional[int]:
        gen = [(i, e) for i, e in enumerate(self.archive) if isinstance(e.get("generation"), int)]
        if not gen:
            return None
        return max(gen, key=lambda ie: (ie[1].get("raw_median_accuracy", 0.0), -ie[1]["generation"]))[0]

    def tested(self, index: Optional[int] = None, name: Optional[str] = None) -> Optional[dict]:
        if index is not None:
            entry = self.evaluated[index] if index < len(self.evaluated) else None
            return entry if entry and entry.get("test_per_question") else None
        for entry in self.evaluated:
            if entry.get("name") == name and entry.get("test_per_question"):
                return entry
        return None


def search_id(mode: str, designer: str, worker: str, rep: str) -> str:
    return f"cpa_{mode}_{designer}_arc_{worker}_{rep}"


def cmd_report(args) -> int:
    grid = yaml.safe_load(open(CELLS_PATH))
    sel = grid.get("selection_arc") or {}
    worker, comparator = sel.get("worker"), sel.get("comparator")
    if not worker:
        raise SystemExit("selection_arc is unset; run the screen first")
    root = args.results_root
    n_tasks = 60
    ref = Cell(root, f"cpa_reftest_arc_{worker}")
    rerun = Cell(root, f"cpa_reftest_arc_{worker}_rerun")
    vote = Cell(root, f"cpa_votetest_arc_{worker}")
    attrib = Cell(root, f"cpa_attrib_arc_{worker}")
    out: Dict[str, object] = {"worker": worker, "comparator": comparator, "searches": {}}
    lines = [f"Worker: {worker}. Fixed comparator (validation-selected): {comparator}.\n"]

    def vec(entry):
        return entry.get("test_per_question") if entry else None

    refs = {}
    for name in ("Chain-of-Thought", "Direct-Grid CoT", "Bare Direct Grid", "Format-Explicit Code CoT"):
        refs[name] = [vec(c.tested(name=name)) for c in (ref, rerun)]
    for name in ("Code Sample Vote (5)", "Direct-Grid Sample Vote (5)"):
        refs[name] = [vec(vote.tested(name=name))]

    rows = []
    for name, vectors in refs.items():
        accs = [pct(float(np.mean(v))) if v else "-" for v in vectors]
        entry = ref.tested(name=name) or vote.tested(name=name) or {}
        res = entry.get("test_resource") or {}
        rows.append([name] + accs + ["-"] * (2 - len(accs)) + [f"{(res.get('credits') or 0) / 300:.3f}"])
    lines.append("### Reference agents on the 60 test tasks (5 passes)\n")
    lines.append(table(["Agent", "Run 1", "Run 2", "Credits/run"], rows))

    searches = {}
    seed_vectors: Dict[str, List[np.ndarray]] = {}
    for mode in MODES:
        for designer in DESIGNERS:
            for rep in REPLICATES:
                cid = search_id(mode, designer, worker, rep)
                cell = Cell(root, cid)
                if not cell.archive:
                    continue
                for e in cell.evaluated:
                    if e.get("generation") == "initial" and e.get("test_per_question"):
                        seed_vectors.setdefault(e["name"], []).append(np.asarray(e["test_per_question"], float))
                idx = cell.selected_index()
                selected = cell.tested(index=idx) if idx is not None else None
                sc = cell.tested(name="Self-Consistency with Chain-of-Thought")
                comp = cell.tested(name=comparator) if comparator else None
                if comp is None and comparator in refs and refs[comparator][0]:
                    comp = {"test_per_question": refs[comparator][0]}
                direct = refs["Direct-Grid CoT"][0]
                fmt = refs["Format-Explicit Code CoT"][0]
                sel_vec = vec(selected)
                provenance = None
                if selected and selected.get("test_worker_calls_per_question"):
                    calls = selected["test_worker_calls_per_question"]
                    zero_correct = sum(1 for c, ok in zip(calls, sel_vec) if ok and c == 0)
                    provenance = {"zero_call_correct_runs": zero_correct,
                                  "zero_call_runs": sum(1 for c in calls if c == 0)}
                vals = [e.get("raw_median_accuracy", 0.0) for e in cell.generated]
                searches[cid] = {
                    "mode": mode, "designer": designer, "rep": rep, "done": cell.done,
                    "generations": len(cell.generated), "attempts": cell.budget.get("attempts"),
                    "selected_name": cell.archive[idx]["name"] if idx is not None else None,
                    "selected_generation": cell.archive[idx]["generation"] if idx is not None else None,
                    "validation": cell.archive[idx].get("raw_median_accuracy") if idx is not None else None,
                    "best_validation": max(vals) if vals else None,
                    "median_validation": float(np.median(vals)) if vals else None,
                    "test": float(np.mean(sel_vec)) if sel_vec else None,
                    "vs_sc": clustered_delta(sel_vec, vec(sc), n_tasks),
                    "vs_comparator": clustered_delta(sel_vec, vec(comp), n_tasks),
                    "vs_direct": clustered_delta(sel_vec, direct, n_tasks),
                    "vs_format": clustered_delta(sel_vec, fmt, n_tasks),
                    "calls_per_run": ((selected or {}).get("test_resource") or {}).get("n_calls", 0) / 300
                    if selected else None,
                    "credits_per_run": (((selected or {}).get("test_resource") or {}).get("credits") or 0) / 300
                    if selected else None,
                    "credits": cell.stats["credits"],
                    "hours": ((cell.stats["last"] - cell.stats["first"]) / 3600) if cell.stats["first"] else None,
                    "non_user_calls": cell.stats["non_user"],
                    "provenance": provenance,
                }
    out["searches"] = searches

    rows = []
    for cid, s in searches.items():
        rows.append([s["mode"], s["designer"], s["rep"], f"{s['generations']} ({s['attempts']})",
                     f"{s['selected_name']} ({s['selected_generation']})"[:60], pct(s["validation"]), pct(s["test"]),
                     fmt_delta(s["vs_comparator"]), fmt_delta(s["vs_sc"]), fmt_delta(s["vs_direct"]),
                     fmt_delta(s["vs_format"]),
                     f"{s['calls_per_run']:.1f}" if s["calls_per_run"] is not None else "-",
                     f"{s['credits_per_run']:.3f}" if s["credits_per_run"] is not None else "-",
                     f"{s['credits']:.0f}", "done" if s["done"] else "incomplete"])
    lines.append("\n### Designer searches (selected design by validation, test on 60 tasks x 5)\n")
    lines.append(table(["Mode", "Designer", "Rep", "Gens (attempts)", "Selected (gen)", "Validation", "Test",
                        "vs comparator", "vs SC", "vs direct-grid CoT", "vs format code CoT", "Calls/run",
                        "Credits/run", "Credits", "State"], rows))
    complete = [s for s in searches.values() if s.get("vs_comparator")]
    hits = sum(1 for s in complete if s["vs_comparator"]["delta"] >= 0.05)
    tests = [s["test"] for s in complete if s["test"] is not None]
    lines.append(f"\nPractical replication rule (>= +5 points over the comparator): {hits} of {len(complete)} "
                 f"searches. Selected test across searches: "
                 f"{pct(min(tests)) if tests else '-'} to {pct(max(tests)) if tests else '-'}"
                 f"{f' (SD {100 * float(np.std(tests, ddof=1)):.1f} points)' if len(tests) > 1 else ''}.")

    pooled = {name: float(np.mean([v.mean() for v in vs])) for name, vs in seed_vectors.items()}
    if pooled:
        lines.append("\n### Seed agents on test, pooled over the search cells\n")
        lines.append(table(["Seed", "Pooled test", "Cells"],
                           [[n, pct(a), str(len(seed_vectors[n]))] for n, a in pooled.items()]))
    out["seeds_pooled"] = pooled

    if attrib.evaluated:
        rows = []
        for entry in attrib.evaluated:
            source = entry.get("source_cell")
            s = searches.get(source, {})
            v = vec(entry)
            rows.append([source, pct(float(np.mean(v))) if v else entry.get("test_error", "-")[:40], pct(s.get("test")),
                         str((s.get("provenance") or {}).get("zero_call_correct_runs", "-"))])
        lines.append("\n### Attribution: selected designs with the worker disabled\n")
        lines.append(table(["Search", "Test, worker disabled", "Test, worker on", "Correct runs with 0 worker calls"],
                           rows))
        out["attribution"] = [{"source": e.get("source_cell"), "test": float(np.mean(vec(e))) if vec(e) else None}
                              for e in attrib.evaluated]

    for suffix, title in (("effort_arc_{w}_low", "low effort"), ("effort_arc_{w}_high", "high effort")):
        cell = Cell(root, "cpa_" + suffix.format(w=worker))
        if cell.evaluated:
            lines.append(f"\n### Worker at {title} (no search)\n")
            lines.append(table(["Agent", "Test"], [[e["name"][:70], pct(float(np.mean(vec(e)))) if vec(e) else "-"]
                                                  for e in cell.evaluated]))
    for target in sel.get("transfer_workers") or []:
        cell = Cell(root, f"cpa_transfer_arc_{target}")
        if cell.evaluated:
            lines.append(f"\n### Transfer to {target}\n")
            lines.append(table(["Agent", "Test"], [[e["name"][:70], pct(float(np.mean(vec(e)))) if vec(e) else "-"]
                                                  for e in cell.evaluated]))
    random_cell = Cell(root, f"cpa_random_arc_{worker}")
    if random_cell.archive:
        idx = random_cell.selected_index()
        sel_entry = random_cell.tested(index=idx) if idx is not None else None
        best_seed_val = max((e.get("raw_median_accuracy", 0) for e in random_cell.archive
                             if e.get("generation") == "initial"), default=None)
        above = sum(1 for e in random_cell.generated if e.get("raw_median_accuracy", 0) > (best_seed_val or 1))
        lines.append(f"\n### Random recombination\n\n{len(random_cell.generated)} designs, {above} above the best "
                     f"seed on validation; selected test {pct(float(np.mean(vec(sel_entry)))) if vec(sel_entry) else '-'}.")

    out_dir = os.path.join(root, "_analysis", "arc")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "report.json"), "w") as handle:
        json.dump(out, handle, indent=2, default=float)
    text = "\n".join(lines) + "\n"
    with open(os.path.join(out_dir, "report.md"), "w") as handle:
        handle.write(text)
    print(text)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results_root", default=os.environ.get("ADAS_COPILOT_RESULTS_ROOT", DEFAULT_RESULTS_ROOT))
    sub = parser.add_subparsers(dest="command", required=True)
    screen = sub.add_parser("screen")
    screen.add_argument("--write", action="store_true", help="fill selection_arc in copilot_cells.yaml")
    sub.add_parser("report")
    args = parser.parse_args()
    return cmd_screen(args) if args.command == "screen" else cmd_report(args)


if __name__ == "__main__":
    sys.exit(main())
