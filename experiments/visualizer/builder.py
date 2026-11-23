"""Dataset assembly and HTML packager for the standalone ADAS Design Explorer."""

from __future__ import annotations

import base64
from collections import defaultdict
import datetime as dt
import gzip
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from experiments.analysis.extract_features import FEATURE_NAMES
from experiments.analysis.lineage import MOTIFS
from . import ast_graph
from .render import (
    DesignReport,
    analyze_code_traits,
    annotate_cell_lineage,
    canonical_ngrams,
    find_call_log,
    jaccard_similarity,
    load_archive_file,
    normalize_thought,
    parse_fitness_score,
    read_runtime_graph,
)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
RESULTS_DIR = ROOT / "experiments" / "results"
COPILOT_DIR = ROOT / "experiments" / "results_copilot"
VENDOR_DIR = ROOT / "visualization" / "vendor"
DEFAULT_OUTPUT = ROOT / "adas-design-explorer.html"

COT = "Chain-of-Thought"
SC = "Self-Consistency with Chain-of-Thought"
DEBATE = "LLM Debate"
REFINE = "Self-Refine (Reflexion)"
QD = "Quality-Diversity"
BOOTSTRAP_RESAMPLES = 2000

DESIGNERS = [
    {"id": "qwen30", "name": "Qwen3-30B-A3B", "short": "Qwen3-30B", "family": "Qwen", "totalB": 30.5, "activeB": 3.4},
    {"id": "qwen35", "name": "Qwen3.5-35B-A3B", "short": "Qwen3.5-35B", "family": "Qwen", "totalB": 34.7, "activeB": 3.5},
    {"id": "nano", "name": "Nemotron-3-Nano", "short": "Nemotron-Nano", "family": "Nemotron", "totalB": 31.6, "activeB": 3.6},
    {"id": "oss20", "name": "gpt-oss-20b", "short": "gpt-oss-20b", "family": "GPT-OSS", "totalB": 20.9, "activeB": 4.2},
    {"id": "oss120", "name": "gpt-oss-120b", "short": "gpt-oss-120b", "family": "GPT-OSS", "totalB": 116.8, "activeB": 5.7},
    {"id": "super", "name": "Nemotron-3-Super", "short": "Nemotron-Super", "family": "Nemotron", "totalB": 120.7, "activeB": 12.8},
    {"id": "qwen14", "name": "Qwen3-14B", "short": "Qwen3-14B", "family": "Qwen", "totalB": 14.8, "activeB": 14.8},
    {"id": "qwen27", "name": "Qwen3.5-27B", "short": "Qwen3.5-27B", "family": "Qwen", "totalB": 26.9, "activeB": 26.9},
    {"id": "haiku", "name": "Claude Haiku 5.5", "short": "Haiku 5.5", "family": "Copilot", "totalB": None, "activeB": None},
    {"id": "luna", "name": "GPT-6 Luna", "short": "GPT-6 Luna", "family": "Copilot", "totalB": None, "activeB": None},
    {"id": "random", "name": "Random recombination", "short": "Random", "family": "Control", "totalB": None, "activeB": None},
    {"id": "gpt35", "name": "GPT-3.5 (Original ADAS)", "short": "GPT-3.5", "family": "OpenAI", "totalB": None, "activeB": None},
    {"id": "seed", "name": "Hand-designed seed", "short": "Seed", "family": "Seed", "totalB": None, "activeB": None},
]

SLUG_TO_DESIGNER = {
    "qwen3-30b-a3b": "qwen30",
    "qwen3.5-35b-a3b": "qwen35",
    "nemotron-3-nano-30b": "nano",
    "gpt-oss-20b": "oss20",
    "gpt-oss-120b": "oss120",
    "nemotron-3-super-120b": "super",
    "qwen3-14b": "qwen14",
    "qwen3.5-27b": "qwen27",
}

VLLM_SPECS = {
    "mmlu": {"prefix": "pan", "label": "MMLU", "worker": "Mistral-7B", "metric": "accuracy", "strongest": SC, "pooled": False, "tasks": None, "broken": 0.30,
             "protocol": "Open-weight vLLM · 8 designers × 30 gens · 128 val / 800 test"},
    "mgsm": {"prefix": "pmg", "label": "MGSM", "worker": "Qwen3-30B-A3B", "metric": "accuracy", "strongest": DEBATE, "pooled": False, "tasks": None, "broken": 0.50,
             "protocol": "Open-weight vLLM · 8 designers × 30 gens · 128 val / 800 test"},
    "drop": {"prefix": "pdr", "label": "DROP", "worker": "Mistral-7B", "metric": "F1", "strongest": SC, "pooled": True, "tasks": None, "broken": 0.30,
             "protocol": "Open-weight vLLM · 3 designers × 30 gens · 128 val / 800 test"},
    "arc": {"prefix": "par", "label": "ARC", "worker": "Phi-4", "metric": "accuracy", "strongest": QD, "pooled": True, "tasks": 60, "broken": None,
            "protocol": "Open-weight vLLM · 3 designers × 25 gens · 20 val / 60 test tasks (5× pass)"},
}

COPILOT_CELLS = [
    ("cp2_claude-haiku-5.5_drop_claude-haiku-5.5_a", "copilot-haiku", "haiku", "Haiku self-design · rep a"),
    ("cp2_claude-haiku-5.5_drop_claude-haiku-5.5_b", "copilot-haiku", "haiku", "Haiku self-design · rep b"),
    ("cp3_effort_drop_claude-haiku-5.5_low", "copilot-haiku", "haiku", "Worker effort low"),
    ("cp3_effort_drop_claude-haiku-5.5_high", "copilot-haiku", "haiku", "Worker effort high"),
    ("cp3_random_drop_claude-haiku-5.5", "copilot-haiku", "random", "Random recombination"),
    ("cpl_seq_gpt-6-luna_drop_gpt-6-luna_a", "copilot-luna", "luna", "Luna self-design · sequential a"),
    ("cpl_seq_gpt-6-luna_drop_gpt-6-luna_b", "copilot-luna", "luna", "Luna self-design · sequential b"),
    ("cpl_batch3_gpt-6-luna_drop_gpt-6-luna_a", "copilot-luna", "luna", "Luna self-design · batch-3 a"),
    ("cpl_batch3_gpt-6-luna_drop_gpt-6-luna_b", "copilot-luna", "luna", "Luna self-design · batch-3 b"),
    ("cpl_seq_claude-haiku-5.5_drop_gpt-6-luna_a", "copilot-luna", "haiku", "Haiku for Luna · sequential a"),
    ("cpl_seq_claude-haiku-5.5_drop_gpt-6-luna_b", "copilot-luna", "haiku", "Haiku for Luna · sequential b"),
    ("cpl_batch3_claude-haiku-5.5_drop_gpt-6-luna_a", "copilot-luna", "haiku", "Haiku for Luna · batch-3 a"),
    ("cpl_batch3_claude-haiku-5.5_drop_gpt-6-luna_b", "copilot-luna", "haiku", "Haiku for Luna · batch-3 b"),
    ("cpl_effort_gpt-6-luna_drop_gpt-6-luna_low", "copilot-luna", "luna", "Luna worker effort low"),
    ("cpl_effort_gpt-6-luna_drop_gpt-6-luna_high", "copilot-luna", "luna", "Luna worker effort high"),
    ("cpl_random_drop_gpt-6-luna", "copilot-luna", "random", "Random recombination"),
]


def _per_unit(vec: np.ndarray, n_tasks: int | None) -> np.ndarray:
    return vec if n_tasks is None else vec.reshape(-1, n_tasks).mean(axis=0)


def _bootstrap_ci(diff: np.ndarray, rng: np.random.Generator) -> dict[str, float]:
    boots = diff[rng.integers(0, len(diff), size=(BOOTSTRAP_RESAMPLES, len(diff)))].mean(axis=1)
    low, high = np.percentile(boots, [2.5, 97.5])
    return {
        "estimate": round(100 * float(diff.mean()), 2),
        "low": round(100 * float(low), 2),
        "high": round(100 * float(high), 2),
    }


def _load_vllm_domain(results_dir: Path, domain: str, rng: np.random.Generator) -> tuple[dict, list[dict], list[dict]]:
    spec = VLLM_SPECS[domain]
    n_tasks = spec["tasks"]
    cell_names = sorted(p.name for p in results_dir.glob(f"{spec['prefix']}_*_a") if p.is_dir())

    raw_cells: dict[str, list[dict[str, Any]]] = {}
    for cell in cell_names:
        archive = json.loads((results_dir / cell / f"{cell}_run_archive.json").read_text(encoding="utf-8"))
        eval_path = results_dir / cell / f"{cell}_run_archive_evaluate.json"
        evaluated = json.loads(eval_path.read_text(encoding="utf-8")) if eval_path.exists() else []
        rows = []
        for i, entry in enumerate(archive):
            t_entry = evaluated[i] if i < len(evaluated) else {}
            v_vec = entry.get("valid_per_question")
            t_vec = t_entry.get("test_per_question") if t_entry and not t_entry.get("test_error") else None
            rows.append({
                "index": i, "entry": entry, "test_entry": t_entry,
                "valid": np.asarray(v_vec, float) if v_vec else None,
                "test": np.asarray(t_vec, float) if t_vec else None,
            })
        raw_cells[cell] = rows

    def seed_vec(rows: list[dict], name: str) -> np.ndarray | None:
        found = next((r for r in rows if r["entry"].get("generation") == "initial" and r["entry"]["name"] == name), None)
        return None if found is None or found["test"] is None else _per_unit(found["test"], n_tasks)

    seed_names = [r["entry"]["name"] for r in next(iter(raw_cells.values())) if r["entry"].get("generation") == "initial"]
    pooled_refs = {}
    for sname in seed_names:
        vecs = [v for v in (seed_vec(rows, sname) for rows in raw_cells.values()) if v is not None]
        if vecs:
            pooled_refs[sname] = np.mean(vecs, axis=0)

    designer_by_id = {d["id"]: d["name"] for d in DESIGNERS}
    cells_out, designs_out = [], []
    for cell, rows in raw_cells.items():
        slug = cell[len(spec["prefix"]) + 1 : -2]
        d_key = SLUG_TO_DESIGNER.get(slug, slug)
        gen_rows = [r for r in rows if isinstance(r["entry"].get("generation"), int) and r["valid"] is not None]
        best_v = max(r["valid"].mean() for r in gen_rows)
        tied = sorted(
            (r for r in gen_rows if abs(r["valid"].mean() - best_v) < 1e-9),
            key=lambda r: (r["entry"]["generation"], r["entry"].get("attempt") or 0),
        )
        selected = tied[0]
        in_cell_refs = {
            r["entry"]["name"]: seed_vec(rows, r["entry"]["name"])
            for r in rows if r["entry"].get("generation") == "initial"
        }
        ref_map = pooled_refs if spec["pooled"] else in_cell_refs
        strongest_vec = ref_map.get(spec["strongest"])

        sel_contrast = (
            _bootstrap_ci(_per_unit(selected["test"], n_tasks) - strongest_vec, rng)
            if selected["test"] is not None and strongest_vec is not None
            else None
        )
        cells_out.append({
            "cell": cell,
            "experiment": domain,
            "designer": d_key,
            "label": designer_by_id.get(d_key, d_key),
            "generations": len(gen_rows),
            "selected": selected["entry"].get("design_id") or f"{cell}/{selected['index']}",
            "selectedName": selected["entry"].get("name"),
            "selectedGeneration": selected["entry"]["generation"],
            "validation": round(100 * float(selected["valid"].mean()), 2),
            "test": None if selected["test"] is None else round(100 * float(selected["test"].mean()), 2),
            "vsStrongest": sel_contrast,
            "strongestName": spec["strongest"],
        })

        for r in rows:
            entry = r["entry"]
            res = entry.get("resource") or {}
            is_gen = isinstance(entry.get("generation"), int)
            contrast = (
                _bootstrap_ci(_per_unit(r["test"], n_tasks) - strongest_vec, rng)
                if is_gen and r["test"] is not None and strongest_vec is not None
                else None
            )
            designs_out.append({
                "id": entry.get("design_id") or f"{cell}/{r['index']}",
                "cell": cell,
                "experiment": domain,
                "designer": "seed" if not is_gen else d_key,
                "name": entry.get("name"),
                "generation": entry.get("generation"),
                "attempt": entry.get("attempt"),
                "seed": not is_gen,
                "selected": r is selected,
                "validation": None if r["valid"] is None else round(100 * float(r["valid"].mean()), 2),
                "test": None if r["test"] is None else round(100 * float(r["test"].mean()), 2),
                "calls": None if res.get("calls_per_question") is None else round(res["calls_per_question"], 2),
                "tokens": None if res.get("tokens_per_question") is None else round(res["tokens_per_question"]),
                "credits": None,
                "vsStrongest": contrast,
                "broken": None if spec["broken"] is None or r["valid"] is None else bool(r["valid"].mean() < spec["broken"]),
                "code": entry.get("code", ""),
                "thought": normalize_thought(entry.get("thought")),
            })

    exp_meta = {
        "id": domain, "label": spec["label"], "worker": spec["worker"],
        "family": "vllm", "metric": spec["metric"], "protocol": spec["protocol"],
        "strongestSeed": spec["strongest"],
    }
    return exp_meta, cells_out, designs_out


def _load_copilot_cells(copilot_dir: Path, rng: np.random.Generator) -> tuple[list[dict], list[dict], list[dict]]:
    exps = [
        {"id": "copilot-haiku", "label": "Copilot DROP · Haiku", "worker": "Claude Haiku 5.5", "family": "copilot",
         "metric": "F1", "protocol": "GitHub Copilot SDK · 20–40 gens · 128 val / 300 test (seeds + top 5 tested)", "strongestSeed": SC},
        {"id": "copilot-luna", "label": "Copilot DROP · Luna", "worker": "GPT-6 Luna", "family": "copilot",
         "metric": "F1", "protocol": "GitHub Copilot SDK · 15–40 gens · 128 val / 300 test (seeds + top 5 tested)", "strongestSeed": SC},
    ]
    cells_out, designs_out = [], []
    for cell, exp_id, d_key, label in COPILOT_CELLS:
        arch_path = copilot_dir / cell / f"{cell}_run_archive.json"
        if not arch_path.exists():
            continue
        eval_path = copilot_dir / cell / f"{cell}_run_archive_evaluate.json"
        archive = json.loads(arch_path.read_text(encoding="utf-8"))
        evaluated = json.loads(eval_path.read_text(encoding="utf-8")) if eval_path.exists() else []

        gen_pairs = [(i, e) for i, e in enumerate(archive) if isinstance(e.get("generation"), int) and e.get("valid_per_question")]
        best_val = max(np.mean(e["valid_per_question"]) for _, e in gen_pairs)
        sel_idx = sorted(
            (e["generation"], e.get("attempt") or 0, i)
            for i, e in gen_pairs if abs(np.mean(e["valid_per_question"]) - best_val) < 1e-9
        )[0][2]

        sc_vec = None
        for i, e in enumerate(archive):
            if e.get("generation") == "initial" and e.get("name") == SC and i < len(evaluated):
                tv = evaluated[i].get("test_per_question")
                if tv:
                    sc_vec = np.asarray(tv, float)
                    break

        sel_test_vec = (
            np.asarray(evaluated[sel_idx]["test_per_question"], float)
            if sel_idx < len(evaluated) and evaluated[sel_idx].get("test_per_question") and not evaluated[sel_idx].get("test_skipped")
            else None
        )
        sel_contrast = _bootstrap_ci(sel_test_vec - sc_vec, rng) if sel_test_vec is not None and sc_vec is not None else None

        cells_out.append({
            "cell": cell, "experiment": exp_id, "designer": d_key, "label": label,
            "generations": len(gen_pairs),
            "selected": archive[sel_idx].get("design_id") or f"{cell}/{sel_idx}",
            "selectedName": archive[sel_idx].get("name"),
            "selectedGeneration": archive[sel_idx].get("generation"),
            "validation": round(100 * float(np.mean(archive[sel_idx]["valid_per_question"])), 2),
            "test": None if sel_test_vec is None else round(100 * float(sel_test_vec.mean()), 2),
            "vsStrongest": sel_contrast,
            "strongestName": SC,
        })

        for idx, entry in enumerate(archive):
            t_entry = evaluated[idx] if idx < len(evaluated) else {}
            t_vec = (
                np.asarray(t_entry["test_per_question"], float)
                if t_entry and t_entry.get("test_per_question") and not t_entry.get("test_error") and not t_entry.get("test_skipped")
                else None
            )
            res = entry.get("resource") or {}
            is_seed = not isinstance(entry.get("generation"), int)
            contrast = _bootstrap_ci(t_vec - sc_vec, rng) if (not is_seed and t_vec is not None and sc_vec is not None) else None
            designs_out.append({
                "id": entry.get("design_id") or f"{cell}/{idx}",
                "cell": cell, "experiment": exp_id,
                "designer": "seed" if is_seed else d_key,
                "name": entry.get("name"),
                "generation": entry.get("generation"),
                "attempt": entry.get("attempt"),
                "seed": is_seed,
                "selected": idx == sel_idx,
                "validation": round(100 * float(np.mean(entry["valid_per_question"])), 2) if entry.get("valid_per_question") else None,
                "test": round(100 * float(t_vec.mean()), 2) if t_vec is not None else None,
                "calls": None if res.get("calls_per_question") is None else round(res["calls_per_question"], 2),
                "tokens": None if res.get("tokens_per_question") is None else round(res["tokens_per_question"]),
                "credits": None if res.get("credits_per_question") is None else round(res["credits_per_question"], 4),
                "vsStrongest": contrast,
                "broken": None,
                "code": entry.get("code", ""),
                "thought": normalize_thought(entry.get("thought")),
            })
    return exps, cells_out, designs_out


def _load_original_gpt35(root: Path) -> tuple[list[dict], list[dict], list[dict]]:
    exps, cells, designs = [], [], []
    for domain in ("mmlu", "mgsm", "drop", "gpqa", "arc"):
        path = root / "results" / f"{domain}_gpt3.5_results.json"
        if not path.exists():
            continue
        raw = json.loads(path.read_text(encoding="utf-8"))
        exp_id = f"gpt35-{domain}"
        cell_id = f"gpt35_{domain}"
        exps.append({
            "id": exp_id, "label": f"GPT-3.5 · {domain.upper()}", "worker": "GPT-3.5-Turbo",
            "family": "gpt35", "metric": "F1" if domain == "drop" else "accuracy",
            "protocol": f"Original ADAS paper archive · {len(raw)} stored designs",
            "strongestSeed": SC,
        })
        parsed = []
        for idx, row in enumerate(raw):
            is_seed = row.get("generation") == "initial"
            val = parse_fitness_score(row.get("fitness"))
            tst = parse_fitness_score(row.get("test_fitness"))
            parsed.append({
                "id": f"{domain}-{idx}", "cell": cell_id, "experiment": exp_id,
                "designer": "seed" if is_seed else "gpt35",
                "name": row.get("name"), "generation": row.get("generation"), "attempt": 1,
                "seed": is_seed, "selected": False,
                "validation": val, "test": tst,
                "calls": None, "tokens": None, "credits": None,
                "vsStrongest": None, "broken": None,
                "code": row.get("code", ""), "thought": normalize_thought(row.get("thought")),
            })
        gen_rows = [r for r in parsed if not r["seed"] and r["validation"] is not None]
        best_val = max((r["validation"] for r in gen_rows), default=None)
        winner = next((r for r in gen_rows if best_val is not None and abs(r["validation"] - best_val) < 1e-9), parsed[-1])
        winner["selected"] = True
        cells.append({
            "cell": cell_id, "experiment": exp_id, "designer": "gpt35",
            "label": f"Original ADAS · {domain.upper()}",
            "generations": len(gen_rows),
            "selected": winner["id"], "selectedName": winner["name"],
            "selectedGeneration": winner["generation"],
            "validation": winner["validation"], "test": winner["test"],
            "vsStrongest": None, "strongestName": SC,
        })
        designs.extend(parsed)
    return exps, cells, designs


def _compute_pca_and_neighbours(
    designs: list[dict[str, Any]],
    grams_by_hash: dict[str, frozenset[tuple[str, ...]]],
    k: int = 4,
) -> tuple[dict[str, Any], list[list[Any]]]:
    """Compute 2D structural PCA coordinates and top-k canonical 4-gram neighbours per experiment."""
    col_names = list(FEATURE_NAMES) + list(MOTIFS)
    mat = np.zeros((len(designs), len(col_names)), dtype=float)
    for idx, d in enumerate(designs):
        feats = d.get("features") or {}
        mset = set(d.get("motifs") or ())
        for fi, fname in enumerate(FEATURE_NAMES):
            mat[idx, fi] = float(feats.get(fname, 0))
        for mi, mname in enumerate(MOTIFS):
            mat[idx, len(FEATURE_NAMES) + mi] = 1.0 if mname in mset else 0.0

    means = mat.mean(axis=0)
    stds = mat.std(axis=0)
    stds[stds < 1e-9] = 1.0
    z = (mat - means) / stds
    u, s_vals, vt = np.linalg.svd(z, full_matrices=False)
    coords = u[:, :2] * s_vals[:2]
    var = s_vals ** 2
    explained = (var[:2] / max(var.sum(), 1e-9)).tolist()
    for idx, d in enumerate(designs):
        d["pca"] = [round(float(coords[idx, 0]), 3), round(float(coords[idx, 1]), 3)]

    loadings = []
    for comp in range(2):
        top_idx = np.argsort(np.abs(vt[comp]))[::-1][:3]
        loadings.append([col_names[i] for i in top_idx])

    # Within-experiment k-NN over canonical 4-gram Jaccard (deduplicating identical seed copies).
    neighbours: list[list[Any]] = []
    by_exp: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for d in designs:
        by_exp[d["experiment"]].append(d)

    for exp_items in by_exp.values():
        seen_seeds: set[str] = set()
        pool = []
        for d in exp_items:
            if d["seed"]:
                if d["name"] in seen_seeds:
                    continue
                seen_seeds.add(d["name"])
                d["canonicalSeed"] = True
            pool.append(d)

        seen_pairs: set[tuple[str, str]] = set()
        for i, da in enumerate(pool):
            ga = grams_by_hash.get(da["hash"], frozenset())
            scored = []
            for j, db in enumerate(pool):
                if i == j:
                    continue
                sim = jaccard_similarity(ga, grams_by_hash.get(db["hash"], frozenset()))
                if sim > 0.05:
                    scored.append((sim, db["id"]))
            scored.sort(key=lambda x: x[0], reverse=True)
            for sim, target_id in scored[:k]:
                pair = (da["id"], target_id) if da["id"] < target_id else (target_id, da["id"])
                if pair not in seen_pairs:
                    seen_pairs.add(pair)
                    neighbours.append([pair[0], pair[1], round(sim, 3)])

    return {"explained": [round(x, 3) for x in explained], "loadings": loadings}, neighbours


def build_dataset(
    *,
    root: Path = ROOT,
    include_original: bool = True,
    extra_archives: Iterable[str | Path] = (),
    seed: int = 0,
) -> tuple[dict[str, Any], dict[str, dict[str, str]]]:
    """Assemble the complete ADAS design dataset and deduplicated code store."""
    rng = np.random.default_rng(seed)
    experiments, cells, designs = [], [], []

    for domain in ("mmlu", "mgsm", "drop", "arc"):
        exp_meta, c_rows, d_rows = _load_vllm_domain(root / "experiments" / "results", domain, rng)
        experiments.append(exp_meta)
        cells.extend(c_rows)
        designs.extend(d_rows)

    cp_exps, cp_cells, cp_designs = _load_copilot_cells(root / "experiments" / "results_copilot", rng)
    experiments.extend(cp_exps)
    cells.extend(cp_cells)
    designs.extend(cp_designs)

    if include_original:
        o_exps, o_cells, o_designs = _load_original_gpt35(root)
        experiments.extend(o_exps)
        cells.extend(o_cells)
        designs.extend(o_designs)

    for extra_idx, extra_path in enumerate(extra_archives):
        extra_records = load_archive_file(extra_path, experiment=f"custom-{extra_idx + 1}")
        if not extra_records:
            continue
        exp_id = extra_records[0]["experiment"]
        cell_id = extra_records[0]["cell"]
        experiments.append({
            "id": exp_id, "label": f"Custom · {Path(extra_path).stem}", "worker": "custom",
            "family": "custom", "metric": "score", "protocol": f"Imported from {Path(extra_path).name}",
            "strongestSeed": SC,
        })
        sel = next((r for r in extra_records if r.get("selected")), extra_records[-1])
        cells.append({
            "cell": cell_id, "experiment": exp_id, "designer": sel.get("designer") or "custom",
            "label": Path(extra_path).stem,
            "generations": sum(1 for r in extra_records if not r["seed"]),
            "selected": sel["id"], "selectedName": sel["name"], "selectedGeneration": sel["generation"],
            "validation": sel.get("validation"), "test": sel.get("test"),
            "vsStrongest": None, "strongestName": SC,
        })
        for rec in extra_records:
            rec.pop("graph", None)
            designs.append(rec)

    graphs: dict[str, dict[str, Any]] = {}
    traits_cache: dict[str, tuple[dict[str, int | float], list[str]]] = {}
    grams_by_hash: dict[str, frozenset[tuple[str, ...]]] = {}
    code_store: dict[str, dict[str, str]] = {}

    for d in designs:
        raw_code = d.get("code") or ""
        digest = hashlib.sha1(raw_code.encode("utf-8")).hexdigest()[:12]
        d["hash"] = digest
        if digest not in graphs:
            graphs[digest] = ast_graph.read(raw_code)
            traits_cache[digest] = analyze_code_traits(raw_code)
            grams_by_hash[digest] = canonical_ngrams(raw_code)
            code_store[digest] = {"code": raw_code, "thought": normalize_thought(d.get("thought"))}
        d["flags"] = graphs[digest].get("flags", {})
        d["features"], d["motifs"] = traits_cache[digest]

    by_cell: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for d in designs:
        by_cell[d["cell"]].append(d)
    for cell_items in by_cell.values():
        annotate_cell_lineage(cell_items, grams_cache=grams_by_hash)

    for d in designs:
        d.pop("code", None)
        d.pop("thought", None)

    pca_meta, neighbours = _compute_pca_and_neighbours(designs, grams_by_hash)

    dataset = {
        "meta": {
            "built": dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
            "nDesigns": len(designs),
            "nDiscovered": sum(1 for d in designs if not d["seed"]),
            "nSeeds": sum(1 for d in designs if d["seed"]),
            "nGraphs": len(graphs),
        },
        "designers": DESIGNERS,
        "experiments": experiments,
        "cells": cells,
        "designs": designs,
        "graphs": graphs,
        "featureNames": list(FEATURE_NAMES),
        "motifNames": list(MOTIFS),
        "pca": pca_meta,
        "neighbours": neighbours,
    }
    return dataset, code_store


def load_discovered_agents(
    *,
    root: Path = ROOT,
    include_original: bool = True,
    extra_archives: Iterable[str | Path] = (),
) -> list[dict[str, Any]]:
    """Return every seed and discovered agent with its code, graph, features, motifs, and lineage."""
    dataset, code_store = build_dataset(root=root, include_original=include_original, extra_archives=extra_archives)
    graphs = dataset["graphs"]
    out = []
    for d in dataset["designs"]:
        c_entry = code_store.get(d["hash"], {})
        out.append({
            **d,
            "graph": graphs.get(d["hash"], {}),
            "code": c_entry.get("code", ""),
            "thought": c_entry.get("thought", ""),
        })
    return out


def inspect_design(
    target: str | Path | dict[str, Any],
    *,
    generation: int | str | None = None,
    index: int | None = None,
    root: Path = ROOT,
    include_runtime: bool = True,
) -> DesignReport:
    """Inspect any ADAS design from inline code, a ``.py``/``.json`` file, or repository ID/name."""
    if isinstance(target, dict) and "code" in target:
        rec = target
        graph = rec.get("graph") or ast_graph.read(rec["code"])
        features, motifs = (
            (rec["features"], rec["motifs"])
            if "features" in rec and "motifs" in rec
            else analyze_code_traits(rec["code"])
        )
        return DesignReport(
            id=str(rec.get("id") or rec.get("name") or "custom"),
            name=str(rec.get("name") or "Custom Design"),
            code=rec["code"],
            thought=normalize_thought(rec.get("thought")),
            experiment=rec.get("experiment"),
            cell=rec.get("cell"),
            designer=rec.get("designer"),
            generation=rec.get("generation"),
            seed=bool(rec.get("seed")),
            selected=bool(rec.get("selected")),
            validation=rec.get("validation"),
            test=rec.get("test"),
            calls=rec.get("calls"),
            tokens=rec.get("tokens"),
            credits=rec.get("credits"),
            graph=graph,
            features=features,
            motifs=motifs,
            lineage={
                "parent": rec.get("parent"),
                "parentSim": rec.get("parentSim"),
                "parentExplicit": rec.get("parentExplicit"),
            },
        )

    if isinstance(target, str) and "def forward" in target:
        graph = ast_graph.read(target)
        features, motifs = analyze_code_traits(target)
        return DesignReport(
            id="inline",
            name="Inline Custom Design",
            code=target,
            graph=graph,
            features=features,
            motifs=motifs,
        )

    candidate_path = Path(target)
    if candidate_path.exists() and candidate_path.is_file():
        records = load_archive_file(candidate_path)
        chosen = _select_record(records, generation=generation, index=index)
        report = inspect_design(chosen, include_runtime=False)
        if include_runtime and candidate_path.suffix == ".json":
            call_log = find_call_log(candidate_path.parent, str(chosen.get("cell") or candidate_path.stem))
            if call_log and isinstance(report.generation, int):
                rt = read_runtime_graph(call_log, generation=report.generation, attempt=chosen.get("attempt"))
                if "nodes" in rt:
                    report.runtime_graph = rt
        return report

    query = str(target).strip()
    if ":" in query and generation is None:
        prefix, suffix = query.rsplit(":", 1)
        if suffix.isdigit():
            query, generation = prefix, int(suffix)
        elif suffix == "initial":
            query, generation = prefix, "initial"

    cell_guess = query.split("/", 1)[0]
    for base in (root / "experiments" / "results", root / "experiments" / "results_copilot"):
        archive_file = base / cell_guess / f"{cell_guess}_run_archive.json"
        if archive_file.is_file():
            records = load_archive_file(archive_file)
            exact = [r for r in records if r["id"] == query]
            chosen = exact[0] if exact else _select_record(records, generation=generation, index=index)
            report = inspect_design(chosen, include_runtime=False)
            if include_runtime and isinstance(report.generation, int):
                call_log = find_call_log(base / cell_guess, cell_guess)
                if call_log:
                    rt = read_runtime_graph(call_log, generation=report.generation, attempt=chosen.get("attempt"))
                    if "nodes" in rt:
                        report.runtime_graph = rt
            return report

    import re as _re

    gpt35_match = _re.fullmatch(r"(?:gpt35[_-])?(arc|drop|gpqa|mgsm|mmlu)(?:-(\d+))?", query)
    if gpt35_match:
        domain, idx_str = gpt35_match.groups()
        orig_path = root / "results" / f"{domain}_gpt3.5_results.json"
        if orig_path.is_file():
            records = load_archive_file(orig_path, experiment=f"gpt35-{domain}", designer="gpt35")
            chosen = _select_record(records, generation=generation, index=int(idx_str) if idx_str is not None else index)
            return inspect_design(chosen, include_runtime=False)

    catalog = load_discovered_agents(root=root, include_original=True)
    q_lower = query.lower()
    matches = [
        r for r in catalog
        if (q_lower in (r.get("name") or "").lower() or q_lower in r["id"].lower() or q_lower in (r.get("cell") or "").lower())
        and (generation is None or str(r.get("generation")) == str(generation))
    ]
    if not matches:
        raise LookupError(f"No discovered agent matched {query!r}.")
    chosen = next((r for r in matches if r.get("selected")), matches[0])
    return inspect_design(chosen, include_runtime=False)


def _select_record(
    records: list[dict[str, Any]],
    *,
    generation: int | str | None = None,
    index: int | None = None,
) -> dict[str, Any]:
    if not records:
        raise ValueError("Archive contains no designs.")
    if index is not None:
        if 0 <= index < len(records):
            return records[index]
        raise ValueError(f"Design index {index} out of range (0..{len(records) - 1}).")
    if generation is not None:
        matches = [r for r in records if r.get("generation") == generation or str(r.get("generation")) == str(generation)]
        if matches:
            return matches[0]
        raise ValueError(f"No design found for generation={generation!r}.")
    selected = next((r for r in records if r.get("selected")), None)
    return selected or records[-1]


def _pack_gzip_b64(obj: Any) -> str:
    raw = json.dumps(obj, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    return base64.b64encode(gzip.compress(raw, 9, mtime=0)).decode("ascii")


def build_explorer_html(
    output: str | Path | None = None,
    *,
    root: Path = ROOT,
    extra_archives: Iterable[str | Path] = (),
) -> Path:
    """Build the standalone offline D3.js ADAS Design Explorer HTML page."""
    dest = Path(output) if output else DEFAULT_OUTPUT
    dataset, code_store = build_dataset(root=root, include_original=True, extra_archives=extra_archives)
    template = (HERE / "template.html").read_text(encoding="utf-8")
    app_js = "\n;\n".join(p.read_text(encoding="utf-8") for p in sorted((HERE / "js").glob("*.js")))
    d3_bundle = (
        f"/*\n{(VENDOR_DIR / 'LICENSE').read_text(encoding='utf-8')}\n*/\n"
        + (VENDOR_DIR / "d3.v7.min.js").read_text(encoding="utf-8")
    )
    replacements = (
        ("/*__D3__*/", d3_bundle),
        ("/*__ATLAS__*/", _pack_gzip_b64(dataset)),
        ("/*__CODE__*/", _pack_gzip_b64(code_store)),
        ("/*__APP__*/", app_js),
    )
    for token, value in replacements:
        if template.count(token) != 1:
            raise ValueError(f"Expected exactly one template token {token!r} in {HERE / 'template.html'}")
        template = template.replace(token, value)

    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(template, encoding="utf-8")
    return dest
