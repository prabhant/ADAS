"""Tooling for the follow-up & rerun GitHub Copilot SDK campaign.

Implements the protocols pre-registered in ``experimental_plan_rerun_copilot.md``:

  cr0-filter-probe  Content-filter and double-billing check on 32 DROP + 16 ARC worker prompts
  c1-prepare        Build the 3-variant ARC-hard v2 dihedral-control test archive
  c1-report         Task-clustered paired bootstrap report for Experiment C1
  c3-prepare        Build post-bugfix re-evaluation archives for the 2 affected cells (Experiment C3)
  c3-report         Paired test F1 + Layer 2 dataflow_graph entropy report for Experiment C3
  c4-audit          Dual-family label audit of family-balanced DROP-hard v2 candidates
  c4-build          Build dataset/drop_hard/drop_hard_v2.jsonl.gz + manifest (1:1:1 balanced)
  c4-report         Hierarchical run+question bootstrap & double-billing cost report for Experiment C4
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import pickle
import random
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from experiments.analysis import dataflow_graph  # noqa: E402
from experiments.local import crossover_splits as cs  # noqa: E402
from experiments.local import run_cell as rc  # noqa: E402

DEFAULT_RESULTS_ROOT = os.environ.get(
    "ADAS_COPILOT_RESULTS_ROOT",
    os.path.join(REPO_ROOT, "experiments", "results_copilot"),
)
ARC_TEST_PKL = os.path.join(REPO_ROOT, "dataset", "arc_hard", "arc_eval12r_test_v1.pkl")
ARC_MANIFEST = os.path.join(REPO_ROOT, "dataset", "arc_hard", "arc_eval12r_v1_manifest.json")
DROP_HARD_V1 = os.path.join(REPO_ROOT, "dataset", "drop_hard", "drop_hard_v1.jsonl.gz")
DROP_HARD_V2 = os.path.join(REPO_ROOT, "dataset", "drop_hard", "drop_hard_v2.jsonl.gz")
DROP_HARD_V2_MANIFEST = os.path.join(REPO_ROOT, "dataset", "drop_hard", "drop_hard_v2_manifest.json")

N_BOOT = 10_000
BOOT_SEED = 0


def load_json(path: str) -> Any:
    with open(path) as handle:
        return json.load(handle)


def write_json(path: str, payload: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as handle:
        json.dump(payload, handle, indent=2)


def paired_boot(diff: np.ndarray, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> dict:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    return {
        "n": int(len(diff)),
        "delta": float(diff.mean()),
        "low": float(np.percentile(means, 2.5)),
        "high": float(np.percentile(means, 97.5)),
    }


def single_boot(vec: np.ndarray, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> dict:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vec), size=(n_boot, len(vec)))
    means = vec[idx].mean(axis=1)
    return {
        "n": int(len(vec)),
        "mean": float(vec.mean()),
        "low": float(np.percentile(means, 2.5)),
        "high": float(np.percentile(means, 97.5)),
    }


def fmt_ci(d: dict, signed: bool = True) -> str:
    val = d["delta"] if "delta" in d else d["mean"]
    if signed:
        return f"{100 * val:+.1f} [{100 * d['low']:+.1f}, {100 * d['high']:+.1f}]"
    return f"{100 * val:.1f} [{100 * d['low']:.1f}, {100 * d['high']:.1f}]"


# ---------------------------------------------------------------------------
# CR0: Content-filter & double-billing check on DROP (32) + ARC (16)
# ---------------------------------------------------------------------------

def _drop_worker_messages(row: dict) -> List[dict]:
    system_prompt = (
        "You are a helpful assistant.\n\n\n\n"
        "Reply EXACTLY with the following JSON format.\n"
        "{'thinking': 'Your thinking.', 'answer': 'Your answer. Directly answer the question. Keep it very concise.'}\n"
        "DO NOT MISS ANY REQUEST FIELDS and ensure that your response is a well-formed JSON object!\n"
    )
    context = row["context"]
    user_prompt = (
        f"# Your Task:\n{context}\n\n"
        "Please think step by step and then solve the task. Give the final answer "
        "in the minimal form the question expects: numbers as bare digits with no "
        "commas or units, spans copied verbatim from the passage, nothing else."
    )
    return [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]


def _arc_worker_messages(task: dict) -> List[dict]:
    system_prompt = (
        "You are a helpful assistant.\n\n"
        "# Output Format:\nReply EXACTLY with the following JSON format.\n"
        "{'thinking': 'Your thinking.', 'code': \"Your code. Don't write tests in your Python code, "
        "ONLY return the `transform` function. DO NOT return anything else. (It will be tested later.)\"}\n"
        "DO NOT MISS ANY REQUEST FIELDS and ensure that your response is a WELL-FORMED JSON object!\n"
    )
    lines = ["Demonstrations:"]
    for idx, pair in enumerate(task["train"]):
        lines.append(f"Example {idx}:")
        lines.append("Input: " + json.dumps(pair["input"], separators=(",", ":")))
        lines.append("Output: " + json.dumps(pair["output"], separators=(",", ":")))
    lines.append("Test input:")
    lines.append(json.dumps(task["test"][0]["input"], separators=(",", ":")))
    user_prompt = (
        "# Your Task:\n" + "\n".join(lines) + "\n\n"
        "# Instruction: \nPlease think step by step and write a Python function "
        "`transform(grid_lst: list[list[int]]) -> list[list[int]]` that solves this task."
    )
    return [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]


def cmd_cr0_filter_probe(args: argparse.Namespace) -> int:
    from experiments.serving.copilot_probe import ProbeGateway

    drop_rows = cs.read_jsonl_gz(DROP_HARD_V1)[:args.n_drop]
    with open(ARC_TEST_PKL, "rb") as handle:
        arc_tasks = pickle.load(handle)[:args.n_arc]

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    report_rows = []
    for model in models:
        probe_args = argparse.Namespace(
            results_root=args.results_root,
            max_credits=None,
            max_concurrency=args.concurrency,
            request_timeout=600.0,
            client_mode="copilot-cli",
            copilot_home=None,
            backend=None,
        )
        probe = ProbeGateway(probe_args, f"cr0_filter_{model}", [model], max_retries=2)
        work = [("drop", i, _drop_worker_messages(r)) for i, r in enumerate(drop_rows)] + [
            ("arc", i, _arc_worker_messages(t)) for i, t in enumerate(arc_tasks)
        ]

        def send_one(item):
            domain, idx, messages = item
            body = {"model": model, "messages": messages, "response_format": {"type": "json_object"}}
            res = probe.post(body, timeout=600.0)
            return domain, idx, res

        try:
            with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
                results = list(pool.map(send_one, work))
            entries = probe.entries()
        finally:
            probe.close()

        summary: Dict[str, Any] = {"model": model}
        for domain in ("drop", "arc"):
            dom_res = [r for d, _, r in results if d == domain]
            n = len(dom_res)
            ok = sum(1 for r in dom_res if r["status"] == 200)
            cf = sum(
                1 for r in dom_res
                if r["status"] == 422 or "content_filter" in str(r.get("error") or "").lower()
            )
            other_err = n - ok - cf
            summary[domain] = {
                "n": n,
                "ok": ok,
                "content_filter": cf,
                "other_error": other_err,
                "content_filter_rate": round(cf / max(n, 1), 4),
                "pass_5pct": (cf / max(n, 1)) < 0.05 and other_err == 0,
                "sample_error": next((str(r.get("error"))[:180] for r in dom_res if r["status"] != 200), None),
            }

        ok_entries = [e for e in entries if not e.get("error")]
        multi = [
            e for e in ok_entries
            if (e.get("n_usage_events") or 0) > 1 or len(e.get("served_models") or []) > 1
        ]
        single = [e for e in ok_entries if e not in multi]
        summary["billing"] = {
            "ledger_entries": len(entries),
            "ok_entries": len(ok_entries),
            "double_billed_calls": len(multi),
            "double_billed_rate": round(len(multi) / max(len(ok_entries), 1), 4),
            "served_models": sorted({m for e in ok_entries for m in (e.get("served_models") or [])}),
            "total_credits": round(sum(float(e.get("credits_charged") or 0.0) for e in entries), 4),
            "mean_single_call_credits": (
                round(statistics.fmean(float(e.get("credits_charged") or 0.0) for e in single), 5)
                if single else None
            ),
            "mean_double_billed_credits": (
                round(statistics.fmean(float(e.get("credits_charged") or 0.0) for e in multi), 5)
                if multi else None
            ),
        }
        report_rows.append(summary)
        print(
            f"{model:22s} | DROP ok {summary['drop']['ok']:2d}/{summary['drop']['n']} "
            f"(cf {summary['drop']['content_filter']:2d}, err {summary['drop']['other_error']:2d}) | "
            f"ARC ok {summary['arc']['ok']:2d}/{summary['arc']['n']} "
            f"(cf {summary['arc']['content_filter']:2d}, err {summary['arc']['other_error']:2d}) | "
            f"dbl {summary['billing']['double_billed_calls']:2d}/{summary['billing']['ok_entries']:2d} "
            f"models={summary['billing']['served_models']}",
            flush=True,
        )

    out_path = os.path.join(
        os.path.abspath(args.results_root),
        "_probes",
        f"cr0_filter_doublebill_{time.strftime('%Y%m%d-%H%M%S')}.json",
    )
    write_json(out_path, {"rows": report_rows})
    print(f"\nreport: {out_path}")
    return 0


# ---------------------------------------------------------------------------
# Experiment C1: ARC-hard v2 non-inverting dihedral control
# ---------------------------------------------------------------------------

def _apply_design_frame(grid: List[List[int]], turns: int, reflected: bool) -> List[List[int]]:
    result = [row[:] for row in grid]
    for _ in range(turns % 4):
        result = [list(row) for row in zip(*result[::-1])]
    return [row[::-1] for row in result] if reflected else result


def _inverting_frame_for_k(k: int) -> Tuple[bool, int]:
    """Return unique (reflected, turns) such that apply_design_frame(_dihedral(G, k), turns, reflected) == G."""
    probe_grid = [[1, 2, 3], [4, 5, 6]]
    relabeled = cs._dihedral(probe_grid, k)
    matches = []
    for reflected in (False, True):
        for turns in range(4):
            if _apply_design_frame(relabeled, turns, reflected) == probe_grid:
                matches.append((reflected, turns))
    assert len(matches) == 1, f"expected unique inverse for k={k}, got {matches}"
    return matches[0]


def _c1_task_key(task: dict) -> str:
    return json.dumps([task["test"][0]["input"], task["train"][0]["input"]], separators=(",", ":"))


def _c1_task_masks() -> Tuple[Dict[str, Tuple[bool, int]], Dict[str, Tuple[bool, int]], List[dict]]:
    manifest = load_json(ARC_MANIFEST)
    test_names = manifest["test"]["tasks"]
    with open(ARC_TEST_PKL, "rb") as handle:
        test_tasks = pickle.load(handle)
    assert len(test_names) == len(test_tasks), f"manifest/pkl length mismatch: {len(test_names)} vs {len(test_tasks)}"

    all_frames = [(reflected, turns) for reflected in (False, True) for turns in range(4)]
    non_inv_map: Dict[str, Tuple[bool, int]] = {}
    rand_drop_map: Dict[str, Tuple[bool, int]] = {}
    meta = []

    for idx, (name, task) in enumerate(zip(test_names, test_tasks)):
        key = _c1_task_key(task)
        assert key not in non_inv_map, f"duplicate fingerprint at task {idx} ({name})"
        # Reproduce exact relabel_task(name, t) RNG sequence from crossover_splits.py.
        rng = random.Random(f"{name}-relabel-v2")
        colours = list(range(1, 10))
        rng.shuffle(colours)
        k = rng.randrange(8)
        inv_frame = _inverting_frame_for_k(k)
        others = [f for f in all_frames if f != inv_frame]
        rand_frame = random.Random(f"{name}-c1-random-drop").choice(others)
        assert rand_frame != inv_frame
        non_inv_map[key] = inv_frame
        rand_drop_map[key] = rand_frame
        meta.append({
            "index": idx,
            "name": name,
            "relabel_k": k,
            "inv_frame": list(inv_frame),
            "rand_drop_frame": list(rand_frame),
        })
    return non_inv_map, rand_drop_map, meta


def _inject_frame_mask(base_code: str, drop_map: Dict[str, Tuple[bool, int]]) -> str:
    target = "    for reflected in (False, True):\n        for turns in range(4):\n"
    assert target in base_code, "could not locate dihedral loop in gen 9 code"
    # Build deterministic task-indexed mask outside the worker prompt.
    mask_literal = repr(drop_map)
    injection = (
        f"    _c1_drop_map = {mask_literal}\n"
        "    _c1_key = json.dumps([self.test_input, self.examples[0]['input']], separators=(',', ':'))\n"
        "    _c1_dropped = _c1_drop_map.get(_c1_key)\n"
        "    for reflected in (False, True):\n"
        "        for turns in range(4):\n"
        "            if _c1_dropped == (reflected, turns):\n"
        "                continue\n"
    )
    return base_code.replace(target, injection, 1)


def cmd_c1_prepare(args: argparse.Namespace) -> int:
    source_cell = "cpx_a_gpt-6-luna_for_gpt-6-luna_a"
    src_path = os.path.join(args.results_root, source_cell, f"{source_cell}_run_archive.json")
    archive = load_json(src_path)
    gen9 = next(e for e in archive if e.get("generation") == 9)
    base_code = gen9["code"]

    non_inv_map, rand_drop_map, meta = _c1_task_masks()
    code_v1 = base_code
    code_v2 = _inject_frame_mask(base_code, non_inv_map)
    code_v3 = _inject_frame_mask(base_code, rand_drop_map)

    entries = [
        {
            "name": "Dihedral-Frame Equivariant Synthesis (8-frame full)",
            "thought": "Experiment C1 Variant 1: exact unmodified code of cpx_a_gpt-6-luna_for_gpt-6-luna_a/g9/a9.",
            "code": code_v1,
            "generation": "initial",
            "control": True,
            "c1_variant": "v1_8frame_full",
        },
        {
            "name": "Dihedral-Frame Equivariant Synthesis (7-frame non-inverting)",
            "thought": "Experiment C1 Variant 2: identical code withholding the unique dihedral frame inverting relabel_task(name, t).",
            "code": code_v2,
            "generation": "initial",
            "control": True,
            "c1_variant": "v2_7frame_non_inverting",
        },
        {
            "name": "Dihedral-Frame Equivariant Synthesis (7-frame random-drop)",
            "thought": "Experiment C1 Variant 3: identical code withholding one uniformly chosen non-inverting frame per task.",
            "code": code_v3,
            "generation": "initial",
            "control": True,
            "c1_variant": "v3_7frame_random_drop",
        },
    ]

    cell_id = args.cell_id
    cell_dir = os.path.join(args.results_root, cell_id)
    os.makedirs(cell_dir, exist_ok=True)
    archive_path = os.path.join(cell_dir, f"{cell_id}_run_archive.json")
    write_json(archive_path, entries)
    write_json(os.path.join(cell_dir, "c1_task_masks.json"), meta)
    k0 = sum(1 for m in meta if m["relabel_k"] == 0)
    print(f"prepared {archive_path} with 3 variants across {len(meta)} ARC-hard v2 test tasks ({k0} tasks have relabel_k=0)")
    return 0


def cmd_c1_report(args: argparse.Namespace) -> int:
    cell_id = args.cell_id
    cell_dir = os.path.join(args.results_root, cell_id)
    eval_path = os.path.join(cell_dir, f"{cell_id}_run_archive_evaluate.json")
    meta = load_json(os.path.join(cell_dir, "c1_task_masks.json"))
    entries = load_json(eval_path)
    n_tasks = len(meta)

    by_variant: Dict[str, np.ndarray] = {}
    for entry in entries:
        vec = np.asarray(entry.get("test_per_question") or [], dtype=float)
        assert len(vec) % n_tasks == 0 and len(vec) > 0, f"bad test_per_question length {len(vec)}"
        task_means = vec.reshape(-1, n_tasks).mean(axis=0)
        by_variant[entry["c1_variant"]] = task_means

    v1 = by_variant["v1_8frame_full"]
    v2 = by_variant["v2_7frame_non_inverting"]
    v3 = by_variant["v3_7frame_random_drop"]

    # Pooled Self-Refine from cpx_aseedtest_archard_gpt-6-luna (exact 71 tasks x 2 passes).
    seed_eval = load_json(os.path.join(
        args.results_root, "cpx_aseedtest_archard_gpt-6-luna",
        "cpx_aseedtest_archard_gpt-6-luna_run_archive_evaluate.json",
    ))
    sr_entry = next(e for e in seed_eval if e.get("name") == "Self-Refine (Reflexion)")
    sr_vec = np.asarray(sr_entry["test_per_question"], dtype=float).reshape(-1, n_tasks).mean(axis=0)

    k_nonzero = np.array([m["relabel_k"] != 0 for m in meta])
    delta_orient_all = paired_boot(v3 - v2)
    delta_orient_knz = paired_boot((v3 - v2)[k_nonzero])
    delta_v1_v2 = paired_boot(v1 - v2)
    delta_v2_sr = paired_boot(v2 - sr_vec)
    delta_v1_sr = paired_boot(v1 - sr_vec)

    report = {
        "cell_id": cell_id,
        "n_tasks": n_tasks,
        "n_tasks_k_nonzero": int(k_nonzero.sum()),
        "variants": {
            "v1_8frame_full": single_boot(v1),
            "v2_7frame_non_inverting": single_boot(v2),
            "v3_7frame_random_drop": single_boot(v3),
            "self_refine_seed": single_boot(sr_vec),
        },
        "comparisons": {
            "delta_orientation_v3_minus_v2_all71": delta_orient_all,
            "delta_orientation_v3_minus_v2_k_nonzero": delta_orient_knz,
            "v1_minus_v2": delta_v1_v2,
            "v2_minus_self_refine": delta_v2_sr,
            "v1_minus_self_refine": delta_v1_sr,
        },
        "decision": {
            "orientation_effect_exceeds_3pt_and_ci_pos": bool(
                delta_orient_all["low"] > 0.0 and delta_orient_all["delta"] > 0.03
            ),
            "v2_beats_self_refine_ci_pos": bool(delta_v2_sr["low"] > 0.0),
        },
    }
    out_path = os.path.join(cell_dir, "c1_report.json")
    write_json(out_path, report)

    print(f"\n## Experiment C1: ARC-hard v2 Dihedral Control ({cell_id}, 71 tasks x 2 passes)\n")
    print(f"- Variant 1 (8-frame full replication):   {fmt_ci(report['variants']['v1_8frame_full'], False)}")
    print(f"- Variant 2 (7-frame non-inverting):      {fmt_ci(report['variants']['v2_7frame_non_inverting'], False)}")
    print(f"- Variant 3 (7-frame random-drop):        {fmt_ci(report['variants']['v3_7frame_random_drop'], False)}")
    print(f"- Self-Refine (pooled seed reference):    {fmt_ci(report['variants']['self_refine_seed'], False)}")
    print(f"- Delta_orientation (V3 - V2, all 71):    {fmt_ci(delta_orient_all)}")
    print(f"- Delta_orientation (V3 - V2, k!=0, n={int(k_nonzero.sum())}): {fmt_ci(delta_orient_knz)}")
    print(f"- Full 8-frame - 7-frame non-inv (V1-V2): {fmt_ci(delta_v1_v2)}")
    print(f"- V2 (non-inverting) - Self-Refine:       {fmt_ci(delta_v2_sr)}")
    print(f"- Decision: orientation_effect>3pt&CI>0={report['decision']['orientation_effect_exceeds_3pt_and_ci_pos']}, "
          f"V2_beats_SelfRefine={report['decision']['v2_beats_self_refine_ci_pos']}")
    print(f"report: {out_path}")
    return 0


# ---------------------------------------------------------------------------
# Experiment C3: Post-bugfix re-evaluation of the 2 affected cells
# ---------------------------------------------------------------------------

C3_CELLS = {
    "cpr_c3_cpx_d_claude-haiku-5.5_for_claude-sonnet-5.5_a": "cpx_d_claude-haiku-5.5_for_claude-sonnet-5.5_a",
    "cpr_c3_cpl_seq_claude-haiku-5.5_drop_gpt-6-luna_a": "cpl_seq_claude-haiku-5.5_drop_gpt-6-luna_a",
}


def cmd_c3_prepare(args: argparse.Namespace) -> int:
    for new_cell, orig_cell in C3_CELLS.items():
        orig_eval = load_json(os.path.join(args.results_root, orig_cell, f"{orig_cell}_run_archive_evaluate.json"))
        # Preserve only the exact entries that were tested in the original cell (7 seeds + top 5 designs).
        entries = []
        for idx, entry in enumerate(orig_eval):
            if not entry.get("test_per_question"):
                continue
            entries.append({
                "thought": entry.get("thought", ""),
                "name": entry["name"],
                "code": entry["code"],
                "generation": entry.get("generation"),
                "design_id": entry.get("design_id"),
                "orig_index": idx,
                "orig_raw_median_accuracy": entry.get("raw_median_accuracy"),
                "orig_test_mean": float(np.mean(entry["test_per_question"])),
            })
        out_dir = os.path.join(args.results_root, new_cell)
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, f"{new_cell}_run_archive.json")
        write_json(out_path, entries)
        print(f"prepared {out_path}: {len(entries)} tested designs copied from {orig_cell}")
    return 0


def cmd_c3_report(args: argparse.Namespace) -> int:
    summary = {}
    for new_cell, orig_cell in C3_CELLS.items():
        new_dir = os.path.join(args.results_root, new_cell)
        new_eval_path = os.path.join(new_dir, f"{new_cell}_run_archive_evaluate.json")
        if not os.path.exists(new_eval_path):
            print(f"[pending] {new_cell}")
            continue
        new_eval = load_json(new_eval_path)
        orig_eval = load_json(os.path.join(args.results_root, orig_cell, f"{orig_cell}_run_archive_evaluate.json"))
        orig_arch = load_json(os.path.join(args.results_root, orig_cell, f"{orig_cell}_run_archive.json"))
        gen_entries = [e for e in orig_arch if isinstance(e.get("generation"), int)]
        sel_gen = max(gen_entries, key=lambda e: (e.get("raw_median_accuracy", 0.0), -e["generation"]))["generation"]

        # Load new call_log.jsonl to verify Layer 2 dataflow_graph per-question entropy.
        call_log_path = os.path.join(new_dir, new_cell, f"{new_cell}_call_log.jsonl")
        call_log = dataflow_graph.load_call_log(call_log_path) if os.path.exists(call_log_path) else []
        n_qidx = sum(1 for r in call_log if r.get("question_idx") is not None)
        df_profile = dataflow_graph.agent_profile(call_log, phase="test") if call_log else {}

        print(f"\n## Experiment C3: {orig_cell} -> {new_cell}\n")
        print(f"call_log records: {len(call_log)} (with non-null question_idx: {n_qidx}), "
              f"Layer 2 overall test unique_graphs={df_profile.get('unique_graphs')}, "
              f"topology_entropy={df_profile.get('topology_entropy')}")
        print("| Gen | Sel | Name | Orig F1 | Fixed F1 | Delta [95% CI] | Layer2 Entropy (test) |")
        print("|---|---|---|---|---|---|---|")
        rows = []
        for entry in new_eval:
            orig = orig_eval[entry["orig_index"]]
            old_vec = np.asarray(orig["test_per_question"], dtype=float)
            new_vec = np.asarray(entry["test_per_question"], dtype=float)
            diff = paired_boot(new_vec - old_vec)
            gen = entry.get("generation")
            is_sel = gen == sel_gen
            g_prof = dataflow_graph.agent_profile(call_log, generation=gen, phase="test") if call_log else {}
            ent = g_prof.get("topology_entropy")
            ent_str = f"{ent:.3f} (u={g_prof.get('unique_graphs')})" if ent is not None else "-"
            print(f"| {gen} | {'*' if is_sel else ''} | {entry['name']} | "
                  f"{100 * old_vec.mean():.2f} | {100 * new_vec.mean():.2f} | {fmt_ci(diff)} | {ent_str} |")
            rows.append({
                "generation": gen,
                "selected": is_sel,
                "name": entry["name"],
                "orig_f1": float(old_vec.mean()),
                "fixed_f1": float(new_vec.mean()),
                "paired_delta": diff,
                "layer2_topology_entropy": ent,
                "layer2_unique_graphs": g_prof.get("unique_graphs"),
            })
        summary[orig_cell] = {
            "rerun_cell": new_cell,
            "call_log_records": len(call_log),
            "call_log_with_question_idx": n_qidx,
            "designs": rows,
        }
    out_path = os.path.join(args.results_root, "_analysis", "c3_reeval_report.json")
    write_json(out_path, summary)
    print(f"\nreport: {out_path}")
    return 0


# ---------------------------------------------------------------------------
# Experiment C4: Unconfounded DROP-hard v2 balanced split & dual-judge audit
# ---------------------------------------------------------------------------

def _ref_scores_for_cell(results_root: str, cell_id: str, pool_size: int) -> List[float]:
    path = os.path.join(results_root, cell_id, f"{cell_id}_run_archive_evaluate.json")
    entries = load_json(path)
    entry = next(e for e in entries if e.get("name") == cs.FORMAT_AGENT)
    per_q = entry.get("test_per_question") or []
    if not per_q or len(per_q) % pool_size:
        raise SystemExit(f"{cell_id}: {len(per_q)} scores for a pool of {pool_size}")
    passes = len(per_q) // pool_size
    order = cs.search_order(pool_size)
    totals = [0.0] * pool_size
    for k, score in enumerate(per_q):
        totals[order[k % pool_size]] += float(score)
    return [t / passes for t in totals]


def _v2_strata(openai_scores: List[float], anthropic_scores: List[float], threshold: float) -> Dict[str, List[int]]:
    strata: Dict[str, List[int]] = {"openai_only": [], "anthropic_only": [], "both": []}
    for i, (oa, an) in enumerate(zip(openai_scores, anthropic_scores)):
        oa_miss = oa < threshold
        an_miss = an < threshold
        if oa_miss and an_miss:
            strata["both"].append(i)
        elif oa_miss:
            strata["openai_only"].append(i)
        elif an_miss:
            strata["anthropic_only"].append(i)
    return strata


def _v2_audit_path(results_root: str, judge_model: str) -> str:
    safe = judge_model.replace("/", "_")
    return os.path.join(results_root, "_xover_splits", f"drop_audit_v2_{safe}.jsonl")


def _load_judge_verdicts(results_root: str, judge_model: str) -> Dict[int, dict]:
    verdicts: Dict[int, dict] = {}
    # Reuse v1 gpt-6.1-sol audit verdicts where available.
    if judge_model == cs.JUDGE_MODEL:
        v1_path = cs.pool_paths(results_root)["audit"]
        verdicts.update(cs.load_audit(v1_path))
    v2_path = _v2_audit_path(results_root, judge_model)
    verdicts.update(cs.load_audit(v2_path))
    return verdicts


def cmd_c4_audit(args: argparse.Namespace) -> int:
    from experiments.serving.copilot_probe import ProbeGateway, _content

    paths = cs.pool_paths(args.results_root)
    manifest = load_json(paths["manifest"])
    rows = cs.read_jsonl_gz(paths["pool"])
    oa_scores = _ref_scores_for_cell(args.results_root, args.openai_ref_cell, manifest["pool_size"])
    an_scores = _ref_scores_for_cell(args.results_root, args.anthropic_ref_cell, manifest["pool_size"])
    strata = _v2_strata(oa_scores, an_scores, args.threshold)
    print(
        f"DROP-hard v2 strata (threshold < {args.threshold}): "
        + ", ".join(f"{k}={len(v)}" for k, v in strata.items())
    )

    # Cap per-stratum candidates deterministically if huge, keeping plenty of headroom for dual-judge filtering.
    candidates_by_stratum: Dict[str, List[int]] = {}
    for sname, idxs in strata.items():
        if args.max_per_stratum and len(idxs) > args.max_per_stratum:
            candidates_by_stratum[sname] = sorted(random.Random(f"v2-pool-{sname}").sample(idxs, args.max_per_stratum))
        else:
            candidates_by_stratum[sname] = list(idxs)
    all_candidates = sorted({i for idxs in candidates_by_stratum.values() for i in idxs})
    print(f"total unique candidates selected for dual-family audit: {len(all_candidates)}")

    judges = [j.strip() for j in args.judges.split(",") if j.strip()]
    for judge_model in judges:
        done = _load_judge_verdicts(args.results_root, judge_model)
        todo = [i for i in all_candidates if i not in done]
        print(f"\njudge {judge_model}: already audited {len(all_candidates) - len(todo)}, remaining {len(todo)}")
        if not todo:
            continue
        probe_args = argparse.Namespace(
            results_root=args.results_root,
            max_credits=None,
            max_concurrency=args.concurrency,
            request_timeout=900.0,
            client_mode="copilot-cli",
            copilot_home=None,
            backend=None,
        )
        probe = ProbeGateway(probe_args, f"c4_audit_{judge_model}", [judge_model], max_retries=5)

        def judge_one(index: int) -> Optional[dict]:
            row = rows[index]
            context = row["context"].rsplit("\nAnswer:", 1)[0]
            golds = " | ".join(g for g in row["ref_text"].split("|") if g.strip())
            body = {
                "model": judge_model,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "audit", "schema": cs.AUDIT_SCHEMA, "strict": True},
                },
                "messages": [
                    {"role": "system", "content": cs.AUDIT_SYSTEM},
                    {"role": "user", "content": cs.AUDIT_USER.format(context=context, golds=golds)},
                ],
            }
            res = probe.post(body)
            try:
                reply = json.loads(_content(res) or "")
                verdict = reply["verdict"]
            except (ValueError, KeyError, TypeError):
                print(f"  [{judge_model}] pool {index}: no verdict ({res.get('status')}: {str(res.get('error'))[:120]})")
                return None
            return {
                "pool_index": index,
                "stock_index": manifest["stock_indices"][index],
                "openai_ref_mean_f1": oa_scores[index],
                "anthropic_ref_mean_f1": an_scores[index],
                "verdict": verdict,
                "reason": reply.get("reason", ""),
                "judge": judge_model,
                "t": time.time(),
            }

        out_path = _v2_audit_path(args.results_root, judge_model)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        written = 0
        try:
            with open(out_path, "a") as out, ThreadPoolExecutor(max_workers=args.concurrency) as pool:
                for rec in pool.map(judge_one, todo):
                    if rec:
                        out.write(json.dumps(rec) + "\n")
                        out.flush()
                        written += 1
        finally:
            credits = sum(float(e.get("credits_charged") or 0.0) for e in probe.entries())
            probe.close()
        print(f"judge {judge_model}: wrote {written}/{len(todo)} verdicts ({credits:.1f} credits)")
    return 0


def cmd_c4_build(args: argparse.Namespace) -> int:
    paths = cs.pool_paths(args.results_root)
    manifest = load_json(paths["manifest"])
    rows = cs.read_jsonl_gz(paths["pool"])
    oa_scores = _ref_scores_for_cell(args.results_root, args.openai_ref_cell, manifest["pool_size"])
    an_scores = _ref_scores_for_cell(args.results_root, args.anthropic_ref_cell, manifest["pool_size"])
    strata = _v2_strata(oa_scores, an_scores, args.threshold)

    judges = [j.strip() for j in args.judges.split(",") if j.strip()]
    verdicts_by_judge = {j: _load_judge_verdicts(args.results_root, j) for j in judges}

    kept_by_stratum: Dict[str, List[int]] = {}
    stratum_stats: Dict[str, dict] = {}
    for sname, idxs in strata.items():
        audited_both = [i for i in idxs if all(i in verdicts_by_judge[j] for j in judges)]
        kept = [i for i in audited_both if all(verdicts_by_judge[j][i]["verdict"] == "correct" for j in judges)]
        kept_by_stratum[sname] = kept
        stratum_stats[sname] = {
            "candidates": len(idxs),
            "audited_both": len(audited_both),
            "both_correct": len(kept),
            "per_judge_correct": {
                j: sum(1 for i in audited_both if verdicts_by_judge[j][i]["verdict"] == "correct")
                for j in judges
            },
        }
        print(f"stratum {sname:15s}: candidates={len(idxs):4d} audited_both={len(audited_both):4d} both_correct={len(kept):4d}")

    # Sample balanced 1:1:1 strata targeting DROP_TARGET (428: 143/143/142, or maximize balance if one stratum is smaller).
    target = cs.DROP_TARGET
    base_quota = target // 3
    rem = target - 3 * base_quota
    # Deterministic order: both gets the extra +1 or +2 if needed so openai_only == anthropic_only!
    quotas = {"openai_only": base_quota, "anthropic_only": base_quota, "both": base_quota + rem}
    min_avail = min(len(kept_by_stratum["openai_only"]), len(kept_by_stratum["anthropic_only"]))
    if min_avail < base_quota:
        # Keep openai_only == anthropic_only strictly equal, fill remaining from `both` up to target!
        quotas["openai_only"] = min_avail
        quotas["anthropic_only"] = min_avail
        quotas["both"] = min(len(kept_by_stratum["both"]), target - 2 * min_avail)
    elif len(kept_by_stratum["both"]) < quotas["both"]:
        quotas["both"] = len(kept_by_stratum["both"])
        left = target - quotas["both"]
        each = min(min_avail, left // 2)
        quotas["openai_only"] = each
        quotas["anthropic_only"] = each

    total_chosen = sum(quotas.values())
    if total_chosen < cs.DROP_MIN:
        raise SystemExit(f"only {total_chosen} dual-audited balanced items available (< {cs.DROP_MIN}); widen threshold")

    chosen_with_stratum: List[Tuple[int, str]] = []
    for sname in ("openai_only", "anthropic_only", "both"):
        pool_s = kept_by_stratum[sname]
        q = quotas[sname]
        picked = sorted(random.Random(f"drop-hard-v2-{sname}").sample(pool_s, q))
        chosen_with_stratum.extend((i, sname) for i in picked)
    chosen_with_stratum.sort(key=lambda pair: pair[0])
    chosen = [i for i, _ in chosen_with_stratum]
    stratum_of = dict(chosen_with_stratum)

    cs.write_jsonl_gz(DROP_HARD_V2, [rows[i] for i in chosen])
    order = cs.search_order(len(chosen))
    split = {pos: ("valid" if rank < cs.DROP_VALID else "test") for rank, pos in enumerate(order)}
    split_counts = {
        sp: {sn: sum(1 for pos, i in enumerate(chosen) if split[pos] == sp and stratum_of[i] == sn)
             for sn in ("openai_only", "anthropic_only", "both")}
        for sp in ("valid", "test")
    }
    records = [
        {
            "file_row": pos,
            "pool_index": i,
            "stock_index": manifest["stock_indices"][i],
            "stratum": stratum_of[i],
            "openai_ref_mean_f1": round(oa_scores[i], 4),
            "anthropic_ref_mean_f1": round(an_scores[i], 4),
            "verdicts": {j: verdicts_by_judge[j][i]["verdict"] for j in judges},
            "split": split[pos],
        }
        for pos, i in enumerate(chosen)
    ]
    digest = cs.sha256(DROP_HARD_V2)
    tag = f"drophard2-{digest[:8]}-v2"
    summary = {
        "file": os.path.relpath(DROP_HARD_V2, REPO_ROOT),
        "sha256": digest,
        "rows": len(chosen),
        "valid_size": cs.DROP_VALID,
        "test_size": len(chosen) - cs.DROP_VALID,
        "shuffle_seed": 0,
        "seed_cache_tag": tag,
        "rule": "experimental_plan_rerun_copilot.md, Experiment C4 (DROP-hard v2 dual-family balanced)",
        "references": {
            "openai": args.openai_ref_cell,
            "anthropic": args.anthropic_ref_cell,
            "agent": cs.FORMAT_AGENT,
            "threshold_mean_f1": args.threshold,
        },
        "judges": judges,
        "pool_size": manifest["pool_size"],
        "pool_sha256": manifest["pool_sha256"],
        "source_sha256": manifest["source_sha256"],
        "strata_stats": stratum_stats,
        "selected_quotas": quotas,
        "split_strata_counts": split_counts,
        "records": records,
    }
    write_json(DROP_HARD_V2_MANIFEST, summary)
    print(f"\nwrote {DROP_HARD_V2}: {len(chosen)} rows (valid {cs.DROP_VALID}, test {len(chosen) - cs.DROP_VALID})")
    print(f"quotas: {quotas}; split breakdown: {split_counts}")
    print(f"sha256: {digest}; seed_cache_tag: {tag}")
    return 0


# ---------------------------------------------------------------------------
# Experiment C4: Hierarchical run + question bootstrap & double-billing report
# ---------------------------------------------------------------------------

def _cell_selected_test_vec(results_root: str, cell_id: str) -> Optional[Tuple[dict, np.ndarray]]:
    arch_path = os.path.join(results_root, cell_id, f"{cell_id}_run_archive.json")
    eval_path = os.path.join(results_root, cell_id, f"{cell_id}_run_archive_evaluate.json")
    if not (os.path.exists(arch_path) and os.path.exists(eval_path)):
        return None
    arch = load_json(arch_path)
    ev = load_json(eval_path)
    gen = [i for i, e in enumerate(arch) if isinstance(e.get("generation"), int)]
    if not gen:
        return None
    sel_i = max(gen, key=lambda i: (arch[i].get("raw_median_accuracy", 0.0), -arch[i]["generation"]))
    if sel_i >= len(ev) or not ev[sel_i].get("test_per_question"):
        return None
    return ev[sel_i], np.asarray(ev[sel_i]["test_per_question"], dtype=float)


def _pooled_ref_vec(results_root: str, cell_ids: Sequence[str], agent_name: str) -> Optional[np.ndarray]:
    vecs = []
    for cid in cell_ids:
        path = os.path.join(results_root, cid, f"{cid}_run_archive_evaluate.json")
        if not os.path.exists(path):
            continue
        for entry in load_json(path):
            if entry.get("name") == agent_name and entry.get("test_per_question"):
                vecs.append(np.asarray(entry["test_per_question"], dtype=float))
    if not vecs:
        return None
    return np.mean(np.stack(vecs, axis=0), axis=0)


def hierarchical_boot(rep_matrix: np.ndarray, ref_vec: Optional[np.ndarray] = None,
                      n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> dict:
    """Two-stage bootstrap: resample runs (axis 0) AND questions (axis 1) with replacement."""
    rng = np.random.default_rng(seed)
    n_runs, n_q = rep_matrix.shape
    diff = rep_matrix - ref_vec[None, :] if ref_vec is not None else rep_matrix
    samples = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        r_idx = rng.integers(0, n_runs, size=n_runs)
        q_idx = rng.integers(0, n_q, size=n_q)
        samples[b] = diff[np.ix_(r_idx, q_idx)].mean()
    return {
        "n_runs": int(n_runs),
        "n_questions": int(n_q),
        "mean": float(diff.mean()),
        "run_sd": float(np.std(diff.mean(axis=1), ddof=1)) if n_runs > 1 else 0.0,
        "low": float(np.percentile(samples, 2.5)),
        "high": float(np.percentile(samples, 97.5)),
    }


def ledger_billing_breakdown(results_root: str, cell_id: str) -> dict:
    path = os.path.join(results_root, cell_id, rc.LEDGER_NAME)
    if not os.path.exists(path):
        return {"calls": 0, "credits": 0.0, "double_billed_calls": 0, "single_call_credits": 0.0, "double_billed_credits": 0.0}
    calls = dbl = 0
    total = single_cr = dbl_cr = 0.0
    with open(path) as handle:
        for line in handle:
            try:
                e = json.loads(line)
            except ValueError:
                continue
            cr = float(e.get("credits_charged") or 0.0)
            calls += 1
            total += cr
            if (e.get("n_usage_events") or 0) > 1 or len(e.get("served_models") or []) > 1:
                dbl += 1
                dbl_cr += cr
            else:
                single_cr += cr
    return {
        "calls": calls,
        "credits": round(total, 2),
        "double_billed_calls": dbl,
        "double_billed_rate": round(dbl / max(calls, 1), 4),
        "single_call_credits": round(single_cr, 2),
        "double_billed_credits": round(dbl_cr, 2),
    }


def cmd_c4_report(args: argparse.Namespace) -> int:
    workers = [w.strip() for w in args.workers.split(",") if w.strip()]
    designers = [d.strip() for d in args.designers.split(",") if d.strip()]
    replicates = [r.strip() for r in args.replicates.split(",") if r.strip()]

    refs: Dict[str, Dict[str, Optional[np.ndarray]]] = {}
    for w in workers:
        ref_cells = [f"cpr_c4_dref_{w}_r1", f"cpr_c4_dref_{w}_r2", f"cpr_c4_dref_{w}_r3"]
        refs[w] = {
            "cot": _pooled_ref_vec(args.results_root, ref_cells, "Chain-of-Thought"),
            "format_cot": _pooled_ref_vec(args.results_root, ref_cells, cs.FORMAT_AGENT),
            "per_run_format_cot": [
                float(v.mean()) for cid in ref_cells
                if (v := _pooled_ref_vec(args.results_root, [cid], cs.FORMAT_AGENT)) is not None
            ],
        }

    cells_report: Dict[str, dict] = {}
    matrices: Dict[Tuple[str, str], np.ndarray] = {}

    print("\n## Experiment C4: DROP-hard v2 Balanced Crossover (n=4 replicates)\n")
    print("### Pooled 3x References (300 test questions)\n")
    print("| Worker | Stock CoT | Format-CoT (pooled 3x) | Format-CoT runs |")
    print("|---|---|---|---|")
    for w in workers:
        cot_v = refs[w]["cot"]
        fc_v = refs[w]["format_cot"]
        runs_s = ", ".join(f"{100 * x:.1f}" for x in refs[w]["per_run_format_cot"])
        print(f"| {w} | {f'{100 * cot_v.mean():.1f}' if cot_v is not None else '-'} | "
              f"{f'{100 * fc_v.mean():.1f}' if fc_v is not None else '-'} | {runs_s or '-'} |")

    print("\n### Designer x Worker Cells\n")
    print("| Worker | Designer | Reps | Mean (SD) | Question-only vs Format-CoT | Hierarchical (run+q) vs Format-CoT | Credits (dbl-bill%) |")
    print("|---|---|---|---|---|---|---|")
    for w in workers:
        fc_v = refs[w]["format_cot"]
        for d in designers:
            rep_vecs = []
            rep_details = []
            total_cr = 0.0
            total_calls = 0
            total_dbl = 0
            for rep in replicates:
                cid = f"cpr_c4_d_{d}_for_{w}_{rep}"
                res = _cell_selected_test_vec(args.results_root, cid)
                bill = ledger_billing_breakdown(args.results_root, cid)
                total_cr += bill["credits"]
                total_calls += bill["calls"]
                total_dbl += bill["double_billed_calls"]
                if res is not None:
                    entry, vec = res
                    rep_vecs.append(vec)
                    rep_details.append({
                        "cell": cid,
                        "rep": rep,
                        "generation": entry.get("generation"),
                        "name": entry.get("name"),
                        "val_f1": entry.get("raw_median_accuracy"),
                        "test_f1": float(vec.mean()),
                        "billing": bill,
                    })
            key = f"{d} -> {w}"
            if rep_vecs:
                mat = np.stack(rep_vecs, axis=0)
                matrices[(d, w)] = mat
                run_means = mat.mean(axis=1)
                q_ci = paired_boot(mat.mean(axis=0) - fc_v) if fc_v is not None else None
                h_ci = hierarchical_boot(mat, fc_v) if fc_v is not None else None
                mean_s = f"{100 * run_means.mean():.1f} ({100 * np.std(run_means, ddof=1):.1f})" if len(run_means) > 1 else f"{100 * run_means.mean():.1f}"
                dbl_pct = 100 * total_dbl / max(total_calls, 1)
                print(f"| {w} | {d} | {len(rep_vecs)}/{len(replicates)} | {mean_s} | "
                      f"{fmt_ci(q_ci) if q_ci else '-'} | {fmt_ci(h_ci) if h_ci else '-'} | "
                      f"{total_cr:.0f} ({dbl_pct:.0f}%) |")
                cells_report[key] = {
                    "worker": w,
                    "designer": d,
                    "n_done": len(rep_vecs),
                    "mean": float(run_means.mean()),
                    "run_sd": float(np.std(run_means, ddof=1)) if len(run_means) > 1 else 0.0,
                    "question_only_vs_format_cot": q_ci,
                    "hierarchical_vs_format_cot": h_ci,
                    "replicates": rep_details,
                    "total_credits": round(total_cr, 2),
                    "double_billed_rate": round(total_dbl / max(total_calls, 1), 4),
                }
            else:
                print(f"| {w} | {d} | 0/{len(replicates)} | - | - | - | {total_cr:.0f} |")

    # Compute 2x2 factorial contrasts (within-family OpenAI and cross-family) where all 4 cells exist.
    contrasts = {}
    def _two_by_two(name: str, d_weak: str, d_strong: str, w_weak: str, w_strong: str):
        keys = [(d_weak, w_weak), (d_strong, w_weak), (d_weak, w_strong), (d_strong, w_strong)]
        if not all(k in matrices for k in keys):
            return
        if refs[w_weak]["format_cot"] is None or refs[w_strong]["format_cot"] is None:
            return
        # Gain over each worker's Format-CoT control.
        g_ww = matrices[(d_weak, w_weak)] - refs[w_weak]["format_cot"][None, :]
        g_sw = matrices[(d_strong, w_weak)] - refs[w_weak]["format_cot"][None, :]
        g_ws = matrices[(d_weak, w_strong)] - refs[w_strong]["format_cot"][None, :]
        g_ss = matrices[(d_strong, w_strong)] - refs[w_strong]["format_cot"][None, :]
        rng = np.random.default_rng(BOOT_SEED)
        n_q = g_ww.shape[1]
        d_eff, w_eff, inter = [], [], []
        for _ in range(N_BOOT):
            q_idx = rng.integers(0, n_q, size=n_q)
            m_ww = g_ww[np.ix_(rng.integers(0, g_ww.shape[0], size=g_ww.shape[0]), q_idx)].mean()
            m_sw = g_sw[np.ix_(rng.integers(0, g_sw.shape[0], size=g_sw.shape[0]), q_idx)].mean()
            m_ws = g_ws[np.ix_(rng.integers(0, g_ws.shape[0], size=g_ws.shape[0]), q_idx)].mean()
            m_ss = g_ss[np.ix_(rng.integers(0, g_ss.shape[0], size=g_ss.shape[0]), q_idx)].mean()
            d_eff.append(0.5 * ((m_sw - m_ww) + (m_ss - m_ws)))
            w_eff.append(0.5 * ((m_ws - m_ww) + (m_ss - m_sw)))
            inter.append((m_ss - m_ws) - (m_sw - m_ww))
        def _stat(arr, point):
            a = np.asarray(arr)
            return {"delta": float(point), "low": float(np.percentile(a, 2.5)), "high": float(np.percentile(a, 97.5))}
        p_ww, p_sw, p_ws, p_ss = g_ww.mean(), g_sw.mean(), g_ws.mean(), g_ss.mean()
        contrasts[name] = {
            "cells": {"weak_for_weak": float(p_ww), "strong_for_weak": float(p_sw),
                      "weak_for_strong": float(p_ws), "strong_for_strong": float(p_ss)},
            "designer_main_effect_hier": _stat(d_eff, 0.5 * ((p_sw - p_ww) + (p_ss - p_ws))),
            "worker_main_effect_hier": _stat(w_eff, 0.5 * ((p_ws - p_ww) + (p_ss - p_sw))),
            "interaction_hier": _stat(inter, (p_ss - p_ws) - (p_sw - p_ww)),
        }

    _two_by_two("within_openai", "gpt-6-luna", "gpt-6.1-sol", "gpt-6-luna", "gpt-6.1-sol")
    _two_by_two("cross_family_anthropic_designers_on_openai_workers",
                "claude-haiku-5.5", "claude-sonnet-5.5", "gpt-6-luna", "gpt-6.1-sol")
    _two_by_two("original_axes_sonnet_worker",
                "claude-haiku-5.5", "claude-sonnet-5.5", "gpt-6-luna", "claude-sonnet-5.5")
    _two_by_two("openai_designers_with_sonnet_worker",
                "gpt-6-luna", "gpt-6.1-sol", "gpt-6-luna", "claude-sonnet-5.5")

    if contrasts:
        print("\n### Hierarchical Two-Stage Bootstrap 2x2 Contrasts (gain over worker's Format-CoT)\n")
        for cname, cdata in contrasts.items():
            print(f"- **{cname}**: designer={fmt_ci(cdata['designer_main_effect_hier'])}, "
                  f"worker={fmt_ci(cdata['worker_main_effect_hier'])}, "
                  f"interaction={fmt_ci(cdata['interaction_hier'])}")

    out_path = os.path.join(args.results_root, "_analysis", "c4_drophard_v2_report.json")
    write_json(out_path, {
        "references": {
            w: {
                "cot": float(v["cot"].mean()) if v["cot"] is not None else None,
                "format_cot": float(v["format_cot"].mean()) if v["format_cot"] is not None else None,
                "per_run_format_cot": v["per_run_format_cot"],
            }
            for w, v in refs.items()
        },
        "cells": cells_report,
        "contrasts": contrasts,
    })
    print(f"\nreport: {out_path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results_root", default=DEFAULT_RESULTS_ROOT)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_cr0 = sub.add_parser("cr0-filter-probe")
    p_cr0.add_argument("--models", required=True)
    p_cr0.add_argument("--n_drop", type=int, default=32)
    p_cr0.add_argument("--n_arc", type=int, default=16)
    p_cr0.add_argument("--concurrency", type=int, default=8)

    p_c1p = sub.add_parser("c1-prepare")
    p_c1p.add_argument("--cell_id", default="cpr_c1_arc_dihedral_gpt-6-luna")

    p_c1r = sub.add_parser("c1-report")
    p_c1r.add_argument("--cell_id", default="cpr_c1_arc_dihedral_gpt-6-luna")

    sub.add_parser("c3-prepare")
    sub.add_parser("c3-report")

    p_c4a = sub.add_parser("c4-audit")
    p_c4a.add_argument("--openai_ref_cell", default="cpx_ref_drop_pool_gpt-5.6-luna")
    p_c4a.add_argument("--anthropic_ref_cell", default="cpr_c4_ref_drop_pool_claude-haiku-4.5")
    p_c4a.add_argument("--judges", default="gpt-6.1-sol,claude-haiku-4.5")
    p_c4a.add_argument("--threshold", type=float, default=0.5)
    p_c4a.add_argument("--max_per_stratum", type=int, default=300)
    p_c4a.add_argument("--concurrency", type=int, default=16)

    p_c4b = sub.add_parser("c4-build")
    p_c4b.add_argument("--openai_ref_cell", default="cpx_ref_drop_pool_gpt-5.6-luna")
    p_c4b.add_argument("--anthropic_ref_cell", default="cpr_c4_ref_drop_pool_claude-haiku-4.5")
    p_c4b.add_argument("--judges", default="gpt-6.1-sol,claude-haiku-4.5")
    p_c4b.add_argument("--threshold", type=float, default=0.5)

    p_c4r = sub.add_parser("c4-report")
    p_c4r.add_argument("--workers", default="gpt-6-luna,gpt-6.1-sol,claude-sonnet-5.5")
    p_c4r.add_argument("--designers", default="gpt-6-luna,gpt-6.1-sol,claude-haiku-5.5,claude-sonnet-5.5")
    p_c4r.add_argument("--replicates", default="a,b,c,d")

    args = parser.parse_args()
    return {
        "cr0-filter-probe": cmd_cr0_filter_probe,
        "c1-prepare": cmd_c1_prepare,
        "c1-report": cmd_c1_report,
        "c3-prepare": cmd_c3_prepare,
        "c3-report": cmd_c3_report,
        "c4-audit": cmd_c4_audit,
        "c4-build": cmd_c4_build,
        "c4-report": cmd_c4_report,
    }[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
