"""Designer x worker crossover (findings_copilot_crossover.md) for the explorer.

Statistics come from experiments/local/crossover_report.py, the study's own report, so the
page and the written tables share one implementation. This module adds what the report
does not keep: every design's trajectory, static motifs, reference costs, the worker-free
attribution, and an operations timeline and spend split from the call ledgers. Nothing
here runs a model or a design; split files are not read.
"""

from __future__ import annotations

import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.local import crossover_report as xr  # noqa: E402
from experiments.local.replication_report import Cell  # noqa: E402

SPLIT = {"drop": "drophard", "arc": "archard"}
KEY = {xr.HAIKU: "haiku", xr.SONNET: "sonnet", xr.LUNA: "luna"}
EXPERIMENT = {("drop", xr.LUNA): "xover-drop-luna", ("drop", xr.SONNET): "xover-drop-sonnet", ("arc", xr.LUNA): "xover-arc-luna"}
# Leave-one-out over the demonstrations, in a design's name, code or rationale. "held-out
# test input" (the task's own test grid) is not leave-one-out.
LOO = re.compile(r"leave[-_ ]?one|\bloo\b|cross[-_ ]?(valid|fit)|held[-_ ]?out(?![-_ ]?test)", re.I)
DIHEDRAL = re.compile(r"dihedral|equivarian", re.I)
ERROR_KIND = (("rate_limit", "rateLimited"), ("content_filter", "filtered"), ("timeout", "timeout"),
              ("fatal", "fatal"), ("transient", "transient"))
BIN_S = 1800


def points(d):
    if not d:
        return None
    return {"estimate": round(100 * d["delta"], 3), "low": round(100 * d["low"], 3), "high": round(100 * d["high"], 3)}


def pc(value, digits=3):
    return None if value is None else round(100 * float(value), digits)


def motif_flags(entry: dict) -> dict:
    blob = "\n".join((entry.get("name") or "", entry.get("code") or "", entry.get("thought") or ""))
    return {"cue": bool(xr.FORMAT_CUE.search(entry.get("code") or "")), "loo": bool(LOO.search(blob)),
            "dihedral": bool(DIHEDRAL.search(blob))}


def per_run(resource: dict, n: int, key: str):
    if not resource or key not in resource or not n:
        return None
    return round(resource[key] / n, 4)


def trajectory(cell: Cell, n_tasks) -> dict:
    """Every entry of a search: validation, test where tested, cost, motifs."""
    selected = cell.selected_index()
    designs, seeds = [], []
    for index, entry in enumerate(cell.archive):
        tested = cell.evaluated[index] if index < len(cell.evaluated) else {}
        vec = tested.get("test_per_question") if tested and not tested.get("test_skipped") else None
        res = entry.get("resource") or {}
        n_test = len(vec or [])
        row = {"id": entry.get("design_id") or f"{cell.id}/{index}", "name": entry.get("name"),
               "val": pc(np.mean(entry["valid_per_question"])) if entry.get("valid_per_question") else None,
               "test": pc(np.mean(vec)) if vec else None,
               "calls": None if res.get("calls_per_question") is None else round(res["calls_per_question"], 2),
               "credits": None if res.get("credits_per_question") is None else round(res["credits_per_question"], 4),
               "testCredits": per_run(tested.get("test_resource") or {}, n_test, "credits"),
               "testCalls": per_run(tested.get("test_resource") or {}, n_test, "n_calls")}
        if isinstance(entry.get("generation"), int):
            row.update(gen=entry["generation"], selected=index == selected, **motif_flags(entry))
            designs.append(row)
        else:
            row["shared"] = bool(tested.get("seed_shared_from"))
            seeds.append(row)
    tested = [d for d in designs if d["test"] is not None]
    best_tested = max((d["test"] for d in tested), default=None)
    chosen = next((d for d in designs if d["selected"]), None)
    return {"designs": designs, "seeds": seeds, "bestTested": best_tested,
            "pickedBest": None if chosen is None or chosen["test"] is None else abs(chosen["test"] - best_tested) < 1e-9}


def references(root: Path, split: str, worker: str, n_tasks) -> dict:
    """One-call reference agents on test: run, re-run, cost per question (ARC: per task run)."""
    prefix = "cpx_dref" if split == "drop" else "cpx_aref"
    names = [xr.COT, xr.FORMAT_COT] if split == "drop" else [xr.COT, *xr.ARC_CONTROLS]
    agents = []
    for name in names:
        row = {"name": name}
        for suffix, key in (("", "run"), ("_rerun", "rerun")):
            cell = Cell(str(root), f"{prefix}_{SPLIT[split]}_{worker}{suffix}")
            entry = next((e for e in cell.evaluated if e.get("name") == name and e.get("test_per_question")), None)
            if entry:
                n = len(entry["test_per_question"])
                row[key] = pc(np.mean(entry["test_per_question"]))
                if key == "run":
                    row["credits"] = per_run(entry.get("test_resource") or {}, n, "credits")
                    row["calls"] = per_run(entry.get("test_resource") or {}, n, "n_calls")
        agents.append(row)
    return {"agents": agents}


def attribution(root: Path) -> list:
    cell = "cpx_aattrib_archard_gpt-6-luna"
    base = root / cell / cell
    archive = json.loads(base.with_name(f"{cell}_run_archive.json").read_text())
    evaluated = json.loads(base.with_name(f"{cell}_run_archive_evaluate.json").read_text())
    rows = []
    for entry, tested in zip(archive, evaluated):
        kinds = tested.get("test_answer_kinds") or {}
        rows.append({"name": entry["name"], "sourceCell": entry["source_cell"], "sourceId": entry.get("source_design_id"),
                     "score": pc(tested.get("test_median_accuracy")), "runs": len(tested.get("test_per_question") or []),
                     "crashed": tested.get("test_crashed_questions"), "kinds": kinds})
    return rows


# --------------------------------------------------------------------------------------
# Ledgers: operations timeline and spend
# --------------------------------------------------------------------------------------

def error_kind(error) -> str | None:
    if not error:
        return None
    text = str(error)
    for prefix, kind in ERROR_KIND:
        if text.startswith(prefix):
            return kind
    return "other"


def cell_group(cell: str) -> str:
    if cell.startswith("_void"):
        return "void"
    if cell.startswith(("_probe", "_xover")):
        return "probe"
    return "reported"


def ledgers(root: Path) -> dict:
    paths = sorted(root.glob("cpx_*/copilot_ledger.jsonl")) + sorted(root.glob("_void_*cpx_*/copilot_ledger.jsonl")) \
        + sorted(root.glob("_probe_xover*/copilot_ledger.jsonl"))
    entries = []
    for path in paths:
        cell = path.parent.name
        with path.open() as handle:
            for line in handle:
                try:
                    e = json.loads(line)
                except ValueError:
                    continue
                entries.append((e["t"], cell, e.get("role"), e.get("model"), error_kind(e.get("error")),
                                float(e.get("credits_charged") or 0.0)))
    entries.sort()
    t0 = entries[0][0]
    n_bins = int((entries[-1][0] - t0) // BIN_S) + 1
    bins = defaultdict(lambda: Counter())
    calls = defaultdict(Counter)
    spend = Counter()
    by_role_model = Counter()
    cells = {}
    for t, cell, role, model, kind, credits in entries:
        group = cell_group(cell)
        spend[group] += credits
        b = int((t - t0) // BIN_S)
        series = "void" if group == "void" else ("designer" if role == "meta" else model)
        bins[b][f"ok:{series}" if kind is None else f"err:{kind}"] += 1
        bins[b]["credits"] += credits
        if group == "reported":
            key = ("Designer" if role == "meta" else "Worker", model)
            calls[key]["calls"] += 1
            calls[key]["ok" if kind is None else kind] += 1
            by_role_model[key] += credits
        info = cells.setdefault(cell, {"cell": cell, "group": group, "start": t, "end": t, "credits": 0.0, "lastMeta": None, "calls": 0})
        info["end"] = t
        info["credits"] += credits
        info["calls"] += 1
        if role == "meta":
            info["lastMeta"] = t
    timeline = []
    for b in range(n_bins):
        row = {k: v for k, v in bins.get(b, {}).items()}
        row["credits"] = round(row.get("credits", 0.0), 2)
        timeline.append(row)
    call_rows = []
    for (role, model), c in sorted(calls.items(), key=lambda kv: (kv[0][0] != "Worker", -kv[1]["calls"])):
        call_rows.append({"role": role, "model": model, "calls": c["calls"], "ok": c["ok"],
                          "rateLimited": c["rateLimited"], "filtered": c["filtered"],
                          "other": c["calls"] - c["ok"] - c["rateLimited"] - c["filtered"],
                          "credits": round(by_role_model[(role, model)], 1)})
    cell_rows = [dict(v, credits=round(v["credits"], 1)) for v in cells.values()]
    # Reported spend by the worker a cell serves (smoke cells and the DROP pool apart).
    by_worker = Counter()
    for v in cells.values():
        if v["group"] != "reported":
            continue
        name = v["cell"]
        if "smoke" in name or "drop_pool" in name:
            by_worker["other"] += v["credits"]
        elif "drophard_claude-sonnet-5.5" in name or "_for_claude-sonnet-5.5" in name:
            by_worker["sonnetDrop"] += v["credits"]
        elif "drophard_gpt-6-luna" in name or (name.startswith("cpx_d_") and name.split("_for_")[-1].startswith("gpt-6-luna")):
            by_worker["lunaDrop"] += v["credits"]
        else:
            by_worker["lunaArc"] += v["credits"]
    return {"t0": t0, "bin": BIN_S, "bins": timeline, "calls": call_rows, "cells": cell_rows,
            "spend": {k: round(v, 1) for k, v in spend.items()}, "total": round(sum(spend.values()), 1),
            "byWorker": {k: round(v, 1) for k, v in by_worker.items()}}


# --------------------------------------------------------------------------------------
# Assembly
# --------------------------------------------------------------------------------------

def build(root: Path) -> dict:
    report = xr.report(str(root))
    report.pop("markdown", None)
    screen = xr.screen(str(root))
    out = {"screen": [], "references": {}, "searches": [], "random": {}, "comparisons": [], "effects": {},
           "vsRandom": [], "attribution": attribution(root), "ops": ledgers(root)}
    for row in screen:
        out["screen"].append({"split": row["dataset"], "worker": KEY[row["worker"]], "cot": pc(row["cot"]),
                              "best": row["best"], "bestValue": pc(row["best_accuracy"]), "verdict": row["verdict"],
                              "agents": sorted(({"name": k, "val": pc(v["accuracy"]), "calls": v["calls"],
                                                 "credits": None if v["credits"] is None else round(v["credits"], 4)}
                                                for k, v in row["agents"].items()), key=lambda a: -a["val"])})
    for split, section in ((k, report[k]) for k in ("drop", "arc")):
        n_tasks = xr.DATASETS[split]["n_tasks"]
        for worker, ref in section["references"].items():
            refs = references(root, split, worker, n_tasks)
            refs.update(control=ref["control"], cot=pc(ref["cot"]), cotRerun=pc(ref["cot_rerun"]),
                        controlTest=pc(ref["control_test"]), controlRerun=pc(ref["control_rerun"]),
                        rerunSpread=points(ref["rerun_spread"]))
            out["references"].setdefault(split, {})[KEY[worker]] = refs
        for s in section["searches"]:
            cell = Cell(str(root), s["cell"])
            traj = trajectory(cell, n_tasks)
            out["searches"].append({
                "split": split, "designer": KEY[s["designer"]], "worker": KEY[s["worker"]], "rep": s["replicate"],
                "cell": s["cell"], "experiment": EXPERIMENT[(split, s["worker"])],
                "selectedName": s.get("selected_name"), "selectedGen": s.get("selected_generation"),
                "bestVal": pc(s.get("best_validation")), "medianVal": pc(s.get("median_validation")),
                "aboveBestSeed": s.get("above_best_seed"), "formatCue": s.get("format_cue"),
                "test": pc(s.get("selected_test")), "bestSeed": s.get("best_seed"), "bestSeedTest": pc(s.get("best_seed_test")),
                "vsBestSeed": points(s.get("vs_best_seed")), "vsSC": points(s.get("vs_sc")), "vsControl": points(s.get("vs_control")),
                "calls": None if s.get("calls_per_question") is None else round(s["calls_per_question"], 2),
                "credits": None if s.get("credits_per_question") is None else round(s["credits_per_question"], 4),
                "searchCredits": s.get("credits"), "designerCredits": s.get("designer_credits"),
                "searchHours": None if cell.search_hours() is None else round(cell.search_hours(), 2),
                **traj})
        for c in section["comparisons"]:
            out["comparisons"].append({"split": split, "worker": KEY[c["worker"]], "a": KEY[c["a"]], "b": KEY[c["b"]],
                                       "rep": c["replicate"], "delta": points(c["delta"])})
        if "crossover" in section:
            names = list(section["crossover"])
            out["effects"] = {"designer": points(section["crossover"][names[0]]),
                              "worker": points(section["crossover"][names[1]]),
                              "interaction": points(section["crossover"][names[2]])}
        r = section["random"]
        rcell = Cell(str(root), r["cell"])
        out["random"][split] = {"cell": r["cell"], "experiment": EXPERIMENT[(split, xr.LUNA)],
                                "bestVal": pc(r.get("best_validation")), "medianVal": pc(r.get("median_validation")),
                                "aboveBestSeed": r.get("above_best_seed"), "test": pc(r.get("selected_test")),
                                "selectedName": r.get("selected_name"), "selectedGen": r.get("selected_generation"),
                                "vsBestSeed": points(r.get("vs_best_seed")), "vsControl": points(r.get("vs_control")),
                                "vsSC": points(r.get("vs_sc")),
                                "credits": None if r.get("credits_per_question") is None else round(r["credits_per_question"], 4),
                                **trajectory(rcell, n_tasks)}
        for v in section.get("designer_vs_random", []):
            out["vsRandom"].append({"split": split, "designer": KEY[v["designer"]], "rep": v["replicate"], "delta": points(v["delta"])})
    validate(out)
    return out


def validate(out: dict) -> None:
    """The headline numbers of findings_copilot_crossover.md, recomputed."""
    def find(split, designer, worker, rep):
        return next(s for s in out["searches"] if (s["split"], s["designer"], s["worker"], s["rep"]) == (split, designer, worker, rep))
    assert len(out["searches"]) == 16 and all(len(s["designs"]) == 15 for s in out["searches"])
    def near(value, written):
        return abs(value - written) <= 0.051
    assert near(find("drop", "sonnet", "sonnet", "a")["test"], 82.1)
    assert near(find("arc", "luna", "luna", "a")["test"], 92.3)
    e = out["effects"]
    assert near(e["designer"]["estimate"], 3.3) and near(e["worker"]["estimate"], 8.2) and near(e["interaction"]["estimate"], 4.7), e
    cues = {(s["designer"], s["worker"], s["rep"]): s["formatCue"] for s in out["searches"] if s["split"] == "drop"}
    assert cues[("luna", "luna", "a")] == 1 and cues[("luna", "luna", "b")] == 5
    assert all(11 <= v <= 15 for k, v in cues.items() if k[0] != "luna"), cues
    loo = {(s["designer"], s["rep"]) for s in out["searches"] if s["split"] == "arc" and any(d["loo"] for d in s["designs"])}
    assert loo == {("sonnet", "a"), ("haiku", "a"), ("luna", "a"), ("luna", "b")}, loo
    assert sum(d["loo"] for d in find("arc", "sonnet", "luna", "a")["designs"]) == 13
    assert all(r["score"] == 0 and r["runs"] == 142 and r["crashed"] == 0 for r in out["attribution"])
    spend = out["ops"]["spend"]
    assert (round(spend["reported"]), round(spend["void"]), round(spend["probe"]), round(out["ops"]["total"])) == (85490, 7621, 313, 93424), spend
    w = out["ops"]["byWorker"]
    assert (round(w["sonnetDrop"]), round(w["lunaDrop"]), round(w["lunaArc"])) == (65476, 3670, 15731), w
    calls = {(r["role"], r["model"]): r for r in out["ops"]["calls"]}
    luna = calls[("Worker", xr.LUNA)]
    assert (luna["calls"], luna["ok"], luna["rateLimited"], luna["filtered"], luna["other"]) == (234202, 228197, 974, 0, 5031), luna
    sonnet = calls[("Worker", xr.SONNET)]
    assert (sonnet["calls"], sonnet["ok"], sonnet["rateLimited"], sonnet["filtered"], sonnet["other"]) == (88502, 84158, 2650, 47, 1647), sonnet
    picked = sum(1 for s in out["searches"] if s["split"] == "arc" and s["pickedBest"])
    assert picked == 2, picked
    assert statistics.mean(s["test"] for s in out["searches"] if s["split"] == "arc") > 80


if __name__ == "__main__":
    import sys
    root = Path(__file__).resolve().parent.parent / "experiments" / "results_copilot"
    data = build(root)
    json.dump({k: v for k, v in data.items() if k != "ops"}, sys.stdout, indent=1)
