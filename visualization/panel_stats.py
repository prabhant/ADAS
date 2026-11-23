"""Per-design records and selection statistics for the search panels.

Reads ``*_run_archive.json`` and ``*_run_archive_evaluate.json`` and reproduces the
protocol used in findings.md: the design is selected on validation only (earliest
generation, then attempt, on ties); intervals are paired bootstraps over test
questions (ARC: over tasks, because the five runs of one task are not independent).
MMLU and MGSM compare against the seed re-run in the same cell; DROP and ARC against
seeds pooled over the panel's cells, as in findings.md and RUNLOG.md.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

COT = "Chain-of-Thought"
SC = "Self-Consistency with Chain-of-Thought"
DEBATE = "LLM Debate"
REFINE = "Self-Refine (Reflexion)"
QD = "Quality-Diversity"
RESAMPLES = 4000

DESIGNERS = {
    "qwen3-30b-a3b": "qwen30", "qwen3.5-35b-a3b": "qwen35", "nemotron-3-nano-30b": "nano",
    "gpt-oss-20b": "oss20", "gpt-oss-120b": "oss120", "nemotron-3-super-120b": "super",
    "qwen3-14b": "qwen14", "qwen3.5-27b": "qwen27",
}
PANELS = {
    "mmlu": {"prefix": "pan", "worker": "Mistral-7B", "metric": "accuracy", "broken": 0.30,
             "references": [SC], "strongest": SC, "pooled": False, "tasks": None},
    "mgsm": {"prefix": "pmg", "worker": "Qwen3-30B-A3B", "metric": "accuracy", "broken": 0.50,
             "references": [DEBATE, SC], "strongest": DEBATE, "pooled": False, "tasks": None},
    "drop": {"prefix": "pdr", "worker": "Mistral-7B", "metric": "F1", "broken": 0.30,
             "references": [SC, DEBATE, COT], "strongest": SC, "pooled": True, "tasks": None},
    "arc": {"prefix": "par", "worker": "Phi-4", "metric": "accuracy", "broken": None,
            "references": [QD, REFINE, SC], "strongest": QD, "pooled": True, "tasks": 60},
}


def load(path: Path):
    with path.open() as handle:
        return json.load(handle)


def cell_records(results: Path, cell: str):
    archive = load(results / cell / f"{cell}_run_archive.json")
    evaluate_path = results / cell / f"{cell}_run_archive_evaluate.json"
    evaluated = load(evaluate_path) if evaluate_path.exists() else []
    records = []
    for index, entry in enumerate(archive):
        test = evaluated[index] if index < len(evaluated) else {}
        if test and test.get("name") != entry.get("name"):
            raise ValueError(f"{cell}: archive and evaluation disagree at {index}")
        valid = entry.get("valid_per_question") or []
        tested = test.get("test_per_question") if test and not test.get("test_error") else None
        records.append({
            "index": index, "entry": entry, "test_entry": test,
            "valid": np.asarray(valid, float) if valid else None,
            "test": np.asarray(tested, float) if tested else None,
        })
    return records


def select(records):
    """Best validation score among generated designs; earliest generation on ties."""
    generated = [r for r in records if isinstance(r["entry"].get("generation"), int) and r["valid"] is not None]
    best = max(r["valid"].mean() for r in generated)
    tied = [r for r in generated if abs(r["valid"].mean() - best) < 1e-9]
    tied.sort(key=lambda r: (r["entry"]["generation"], r["entry"].get("attempt") or 0))
    return tied[0], tied


def per_unit(vector: np.ndarray, n_tasks: int | None) -> np.ndarray:
    """Per-question scores, or per-task means for ARC (pass-major layout)."""
    return vector if n_tasks is None else vector.reshape(-1, n_tasks).mean(axis=0)


def bootstrap(diff: np.ndarray, rng) -> dict:
    boots = diff[rng.integers(0, len(diff), size=(RESAMPLES, len(diff)))].mean(axis=1)
    low, high = np.percentile(boots, [2.5, 97.5])
    return {"estimate": round(100 * float(diff.mean()), 2), "low": round(100 * float(low), 2),
            "high": round(100 * float(high), 2)}


def panel(results: Path, domain: str, seed: int = 0) -> dict:
    spec = PANELS[domain]
    rng = np.random.default_rng(seed)
    n_tasks = spec["tasks"]
    cells = sorted(p.name for p in results.glob(f"{spec['prefix']}_*_a") if p.is_dir())
    loaded = {cell: cell_records(results, cell) for cell in cells}

    def seed_vector(records, name):
        found = next((r for r in records if r["entry"].get("generation") == "initial" and r["entry"]["name"] == name), None)
        return None if found is None or found["test"] is None else per_unit(found["test"], n_tasks)

    seed_names = [r["entry"]["name"] for r in next(iter(loaded.values())) if r["entry"].get("generation") == "initial"]
    pooled = {}
    for name in seed_names:
        vectors = [v for v in (seed_vector(records, name) for records in loaded.values()) if v is not None]
        pooled[name] = np.mean(vectors, axis=0)
    pooled_test = {name: round(100 * float(v.mean()), 2) for name, v in pooled.items()}

    out_cells, designs = [], []
    for cell, records in loaded.items():
        key = cell[len(spec["prefix"]) + 1:-2]
        selected, tied = select(records)
        in_cell = {r["entry"]["name"]: seed_vector(records, r["entry"]["name"])
                   for r in records if r["entry"].get("generation") == "initial"}
        reference_vectors = pooled if spec["pooled"] else in_cell
        references = {}
        for name in spec["references"]:
            reference = reference_vectors.get(name)
            if selected["test"] is None or reference is None:
                references[name] = None
            else:
                references[name] = bootstrap(per_unit(selected["test"], n_tasks) - reference, rng)
        seed_mean = np.mean([v.mean() for v in in_cell.values() if v is not None])
        strongest = reference_vectors.get(spec["strongest"])
        for record in records:
            entry, test_entry = record["entry"], record["test_entry"] or {}
            resource = entry.get("resource") or {}
            test_resource = test_entry.get("test_resource") or {}
            generated = isinstance(entry.get("generation"), int)
            contrast = None
            if record["test"] is not None and generated and strongest is not None:
                contrast = bootstrap(per_unit(record["test"], n_tasks) - strongest, rng)
            n_test = len(record["test"]) if record["test"] is not None else 0
            designs.append({
                "id": entry.get("design_id") or f"{cell}/{record['index']}",
                "cell": cell, "designer": DESIGNERS.get(key, key), "experiment": domain,
                "name": entry.get("name"), "generation": entry.get("generation"),
                "attempt": entry.get("attempt"), "seed": not generated,
                "validation": None if record["valid"] is None else round(100 * float(record["valid"].mean()), 2),
                "test": None if record["test"] is None else round(100 * float(record["test"].mean()), 2),
                "testError": bool(test_entry.get("test_error")),
                "calls": None if resource.get("calls_per_question") is None else round(resource["calls_per_question"], 2),
                "tokens": None if resource.get("tokens_per_question") is None else round(resource["tokens_per_question"]),
                "testCalls": round(test_resource["n_calls"] / n_test, 2) if n_test and test_resource.get("n_calls") else None,
                "selected": record is selected, "tied": len(tied) > 1 and record in tied,
                "vsStrongest": contrast,
                # A bound that rounds to 0.0 touches zero, as in the written tables.
                "significance": None if contrast is None else ("better" if contrast["low"] >= 0.05 else "worse" if contrast["high"] <= -0.05 else "same"),
                "broken": None if spec["broken"] is None or record["valid"] is None else bool(record["valid"].mean() < spec["broken"]),
                "code": entry.get("code", ""), "thought": entry.get("thought", ""),
            })
        generated = [r for r in records if isinstance(r["entry"].get("generation"), int)]
        tested = [r for r in generated if r["test"] is not None]
        out_cells.append({
            "cell": cell, "designer": DESIGNERS.get(key, key), "generations": len(generated),
            "attempts": max((r["entry"].get("attempt") or 0) for r in generated),
            "selected": selected["entry"].get("design_id"), "selectedName": selected["entry"]["name"],
            "selectedGeneration": selected["entry"]["generation"],
            "validation": round(100 * float(selected["valid"].mean()), 2),
            "test": None if selected["test"] is None else round(100 * float(selected["test"].mean()), 2),
            "tied": len(tied), "references": references,
            "tiedTests": [None if r["test"] is None else round(100 * float(r["test"].mean()), 2) for r in tied],
            "meanCalls": round(float(np.mean([r["entry"]["resource"]["calls_per_question"] for r in generated if r["entry"].get("resource")])), 2),
            "selectedCalls": None if not selected["entry"].get("resource") else round(selected["entry"]["resource"]["calls_per_question"], 2),
            "aboveSeedMean": [int(sum(r["test"].mean() >= seed_mean for r in tested)), len(tested)],
            "broken": None if spec["broken"] is None else [int(sum(r["valid"].mean() < spec["broken"] for r in generated)), len(generated)],
            "untested": len(generated) - len(tested),
        })
    working = [d for d in designs if not d["seed"] and d["test"] is not None
               and (spec["broken"] is None or d["validation"] >= 100 * spec["broken"])]
    return {"experiment": domain, "worker": spec["worker"], "metric": spec["metric"],
            "strongest": spec["strongest"], "references": spec["references"], "pooled": spec["pooled"],
            "brokenThreshold": spec["broken"], "pooledSeedTest": pooled_test, "cells": out_cells,
            "designs": designs, "spearman": spearman([d["validation"] for d in working], [d["test"] for d in working]),
            "spearmanN": len(working)}


def average_rank(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values))
    ordered = values[order]
    i = 0
    while i < len(values):
        j = i
        while j + 1 < len(values) and ordered[j + 1] == ordered[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2
        i = j + 1
    return ranks


def spearman(x, y):
    if len(x) < 3:
        return None
    rx, ry = average_rank(np.asarray(x, float)), average_rank(np.asarray(y, float))
    return round(float(np.corrcoef(rx, ry)[0, 1]), 3)
