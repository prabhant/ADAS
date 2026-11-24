"""Build the crossover study's unsaturated DROP and ARC splits.

The rules are fixed in experimental_plan_copilot_crossover.md ("Unsaturated splits").
None of them reads a result from the study's designers or workers.

    python experiments/local/crossover_splits.py drop-pool
    python experiments/local/run_cell.py cpx_ref_drop_pool_gpt-5.6-luna   # reference, 2 passes
    python experiments/local/crossover_splits.py drop-audit               # GPT-6.1 Sol label audit
    python experiments/local/crossover_splits.py drop-build
    python experiments/local/crossover_splits.py arc-build
"""

import argparse
import glob
import gzip
import hashlib
import json
import os
import pickle
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)

DEFAULT_RESULTS_ROOT = os.environ.get("ADAS_COPILOT_RESULTS_ROOT",
                                      os.path.join(REPO_ROOT, "experiments", "results_copilot"))
STOCK_DROP = os.path.join(REPO_ROOT, "dataset", "drop_v0_dev.jsonl.gz")
DROP_OUT_DIR = os.path.join(REPO_ROOT, "dataset", "drop_hard")
ARC_OUT_DIR = os.path.join(REPO_ROOT, "dataset", "arc_hard")
ARC_EVAL_DIR = os.path.join(REPO_ROOT, "dataset", "ARC-800-tasks", "evaluation")

POOL_NAME = "drop_pool_v1"
REFERENCE_CELL = "cpx_ref_drop_pool_gpt-5.6-luna"
FORMAT_AGENT = "Chain-of-Thought, minimal answer format"
JUDGE_MODEL = "gpt-6.1-sol"

# The stock split the earlier campaigns used: _drop/search.py's loader at shuffle seed 0.
STOCK_VALID, STOCK_TEST = 128, 800
DROP_TARGET, DROP_VALID, DROP_MIN = 428, 128, 300
ARC_MAX_SIDE, ARC_VALID, ARC_TEST = 12, 30, 71

AUDIT_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["correct", "incorrect", "ambiguous"]},
        "reason": {"type": "string"},
    },
    "required": ["verdict", "reason"],
    "additionalProperties": False,
}
AUDIT_SYSTEM = ("You audit the answer key of DROP, a reading-comprehension benchmark. "
                "Judge only from the passage. Reply in JSON.")
AUDIT_USER = """{context}

Answer key: {golds}
(If several are listed, any one of them is accepted. Scoring compares numbers, dates and
spans after normalising case, articles and punctuation.)

Is this answer key right for the question?
- "correct": a careful reader of the passage gives this answer (or one of the listed ones),
  and the question has one clear answer.
- "incorrect": the key is wrong.
- "ambiguous": the question admits another reasonable answer the key does not cover, or it
  cannot be answered from the passage."""


def sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl_gz(path: str) -> List[dict]:
    with gzip.open(path, "rt") as handle:
        return [json.loads(line) for line in handle]


def write_jsonl_gz(path: str, rows: List[dict]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # mtime=0 keeps the file, and so its hash, identical across rebuilds.
    with open(path, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as handle:
        for row in rows:
            handle.write((json.dumps(row, sort_keys=True) + "\n").encode())


def search_order(n: int, seed: int = 0) -> List[int]:
    """The order _drop/search.py visits a split file's records in (random.shuffle at seed)."""
    order = list(range(n))
    random.seed(seed)
    random.shuffle(order)
    return order


def pool_paths(results_root: str) -> Dict[str, str]:
    base = os.path.join(results_root, "_xover_splits")
    return {"dir": base, "pool": os.path.join(base, f"{POOL_NAME}.jsonl.gz"),
            "manifest": os.path.join(base, f"{POOL_NAME}.json"),
            "audit": os.path.join(base, "drop_audit_v1.jsonl")}


# ---------------------------------------------------------------------------
# DROP
# ---------------------------------------------------------------------------

def cmd_drop_pool(args: argparse.Namespace) -> int:
    rows = read_jsonl_gz(STOCK_DROP)
    # The stock loader drops the first and last records (the few-shot examples), then
    # shuffles; the earlier campaigns used the first 128 + 800 of that order.
    inner = list(range(1, len(rows) - 1))
    order = search_order(len(inner))
    used = {inner[i] for i in order[:STOCK_VALID + STOCK_TEST]} | {0, len(rows) - 1}
    used_contexts = {rows[i]["context"] for i in used}
    seen, pool = set(), []
    for index, row in enumerate(rows):
        if index in used or row["context"] in used_contexts or row["context"] in seen:
            continue
        seen.add(row["context"])
        pool.append(index)
    paths = pool_paths(args.results_root)
    write_jsonl_gz(paths["pool"], [rows[i] for i in pool])
    manifest = {"source": os.path.relpath(STOCK_DROP, REPO_ROOT), "source_sha256": sha256(STOCK_DROP),
                "excluded_stock_split": len(used), "pool_size": len(pool), "stock_indices": pool,
                "pool_sha256": sha256(paths["pool"])}
    with open(paths["manifest"], "w") as handle:
        json.dump(manifest, handle)
    print(f"pool: {len(pool)} of {len(rows)} records ({len(used)} used by the stock split, "
          f"{len(rows) - len(used) - len(pool)} duplicates) -> {paths['pool']}")
    print(f"reference cell test_size: {len(pool)}")
    return 0


def reference_scores(results_root: str, pool_size: int) -> List[float]:
    """Mean F1 of the reference's passes per pool record (pool order)."""
    path = os.path.join(results_root, REFERENCE_CELL, f"{REFERENCE_CELL}_run_archive_evaluate.json")
    with open(path) as handle:
        entries = json.load(handle)
    entry = next(e for e in entries if e.get("name") == FORMAT_AGENT)
    per_question = entry.get("test_per_question") or []
    if not per_question or len(per_question) % pool_size:
        raise SystemExit(f"{REFERENCE_CELL}: {len(per_question)} scores for a pool of {pool_size}")
    passes = len(per_question) // pool_size
    order = search_order(pool_size)
    totals = [0.0] * pool_size
    for k, score in enumerate(per_question):
        totals[order[k % pool_size]] += float(score)
    return [t / passes for t in totals]


def load_audit(path: str) -> Dict[int, dict]:
    verdicts = {}
    if os.path.exists(path):
        with open(path) as handle:
            for line in handle:
                record = json.loads(line)
                verdicts[record["pool_index"]] = record
    return verdicts


def candidates(scores: List[float], threshold: float) -> List[int]:
    return [i for i, s in enumerate(scores) if s < threshold]


def _audit_args(args: argparse.Namespace) -> argparse.Namespace:
    return argparse.Namespace(results_root=args.results_root, max_credits=args.max_credits,
                              max_concurrency=args.concurrency, request_timeout=900.0,
                              client_mode="copilot-cli", copilot_home=None, backend=None)


def cmd_drop_audit(args: argparse.Namespace) -> int:
    from experiments.serving.copilot_probe import ProbeGateway, _content

    paths = pool_paths(args.results_root)
    with open(paths["manifest"]) as handle:
        manifest = json.load(handle)
    rows = read_jsonl_gz(paths["pool"])
    scores = reference_scores(args.results_root, manifest["pool_size"])
    todo_all = candidates(scores, args.threshold)
    done = load_audit(paths["audit"])
    todo = [i for i in todo_all if i not in done]
    print(f"candidates below mean F1 {args.threshold}: {len(todo_all)}; to audit: {len(todo)}")
    if not todo:
        return 0
    probe = ProbeGateway(_audit_args(args), "xover_drop_audit", [JUDGE_MODEL], max_retries=5)

    def judge(index: int) -> Optional[dict]:
        row = rows[index]
        context = row["context"].rsplit("\nAnswer:", 1)[0]
        golds = " | ".join(g for g in row["ref_text"].split("|") if g.strip())
        body = {"model": JUDGE_MODEL, "response_format": {
            "type": "json_schema", "json_schema": {"name": "audit", "schema": AUDIT_SCHEMA, "strict": True}},
            "messages": [{"role": "system", "content": AUDIT_SYSTEM},
                         {"role": "user", "content": AUDIT_USER.format(context=context, golds=golds)}]}
        result = probe.post(body)
        try:
            reply = json.loads(_content(result) or "")
            verdict = reply["verdict"]
        except (ValueError, KeyError, TypeError):
            print(f"  pool {index}: no verdict ({result.get('status')}: {str(result.get('error'))[:120]})")
            return None
        return {"pool_index": index, "stock_index": manifest["stock_indices"][index],
                "reference_mean_f1": scores[index], "verdict": verdict, "reason": reply.get("reason", ""),
                "judge": JUDGE_MODEL, "t": time.time()}

    written = 0
    try:
        with open(paths["audit"], "a") as out, ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            for record in pool.map(judge, todo):
                if record:
                    out.write(json.dumps(record) + "\n")
                    out.flush()
                    written += 1
    finally:
        credits = sum(e["credits_charged"] for e in probe.entries())
        probe.close()
    print(f"audited {written} of {len(todo)}; {credits:.1f} credits")
    return 0 if written == len(todo) else 1


def cmd_drop_build(args: argparse.Namespace) -> int:
    paths = pool_paths(args.results_root)
    with open(paths["manifest"]) as handle:
        manifest = json.load(handle)
    rows = read_jsonl_gz(paths["pool"])
    scores = reference_scores(args.results_root, manifest["pool_size"])
    verdicts = load_audit(paths["audit"])
    pool = candidates(scores, args.threshold)
    missing = [i for i in pool if i not in verdicts]
    if missing:
        raise SystemExit(f"{len(missing)} candidates are not audited yet; run drop-audit")
    kept = [i for i in pool if verdicts[i]["verdict"] == "correct"]
    counts = {v: sum(1 for i in pool if verdicts[i]["verdict"] == v) for v in ("correct", "incorrect", "ambiguous")}
    print(f"candidates {len(pool)} (mean F1 < {args.threshold}); verdicts {counts}")
    if len(kept) < DROP_MIN:
        print(f"only {len(kept)} kept (< {DROP_MIN}): by the plan, rerun drop-audit and drop-build "
              f"with --threshold 1.0")
        return 1
    chosen = sorted(random.Random(0).sample(kept, DROP_TARGET)) if len(kept) >= DROP_TARGET else kept
    out = os.path.join(DROP_OUT_DIR, f"drop_hard_v1.jsonl.gz")
    write_jsonl_gz(out, [rows[i] for i in chosen])
    order = search_order(len(chosen))
    split = {pos: ("valid" if rank < DROP_VALID else "test") for rank, pos in enumerate(order)}
    records = [{"file_row": pos, "pool_index": i, "stock_index": manifest["stock_indices"][i],
                "reference_mean_f1": round(scores[i], 4), "verdict": verdicts[i]["verdict"],
                "split": split[pos]} for pos, i in enumerate(chosen)]
    summary = {"file": os.path.relpath(out, REPO_ROOT), "sha256": sha256(out), "rows": len(chosen),
               "valid_size": DROP_VALID, "test_size": len(chosen) - DROP_VALID, "shuffle_seed": 0,
               "seed_cache_tag": f"drophard-{sha256(out)[:8]}-v1",
               "rule": "experimental_plan_copilot_crossover.md, DROP-hard (v1)",
               "reference": {"cell": REFERENCE_CELL, "agent": FORMAT_AGENT, "threshold_mean_f1": args.threshold},
               "judge": JUDGE_MODEL, "pool_size": manifest["pool_size"], "pool_sha256": manifest["pool_sha256"],
               "source_sha256": manifest["source_sha256"], "candidates": len(pool), "verdicts": counts,
               "kept": len(kept), "records": records}
    with open(os.path.join(DROP_OUT_DIR, "drop_hard_v1_manifest.json"), "w") as handle:
        json.dump(summary, handle, indent=1)
    print(f"wrote {out}: {len(chosen)} rows (valid {DROP_VALID}, test {len(chosen) - DROP_VALID}); "
          f"sha256 {summary['sha256']}; seed_cache_tag {summary['seed_cache_tag']}")
    return 0


# ---------------------------------------------------------------------------
# ARC
# ---------------------------------------------------------------------------

def _max_side(task: dict) -> int:
    grids = [pair[k] for pair in task["train"] for k in ("input", "output")]
    grids += [pair[k] for pair in task["test"] for k in ("input", "output")]
    return max(max(len(g), max((len(r) for r in g), default=0)) for g in grids)


def _dihedral(grid: List[List[int]], k: int) -> List[List[int]]:
    """One of the 8 rotations and reflections of a grid (k in 0..7; 0 is the identity)."""
    out = [list(row) for row in grid]
    if k >= 4:
        out = [list(row) for row in zip(*out)]
    for _ in range(k % 4):
        out = [list(row) for row in zip(*out[::-1])]
    return out


def relabel_task(name: str, task: dict) -> dict:
    """The task under a fixed colour permutation (0 kept) and a fixed dihedral transform.

    Applied to every grid of the task alike, so its rule maps to an equivalent rule and
    the task stays solvable, while its grids no longer match the public ARC files.
    """
    rng = random.Random(f"{name}-relabel-v2")
    colours = list(range(1, 10))
    rng.shuffle(colours)
    mapping = {0: 0, **{c: colours[c - 1] for c in range(1, 10)}}
    k = rng.randrange(8)

    def grid(g):
        return [[mapping[v] for v in row] for row in _dihedral(g, k)]

    return {split: [{key: grid(pair[key]) for key in pair} for pair in task[split]] for split in ("train", "test")}


def cmd_arc_build(args: argparse.Namespace) -> int:
    lo, hi, n_valid, n_test, tag = (12, 16, 25, 66, "tier2") if args.tier == 2 else (0, ARC_MAX_SIDE, ARC_VALID,
                                                                                    ARC_TEST, "eval12")
    if args.relabel:
        tag += "r"
    eligible = []
    for path in sorted(glob.glob(os.path.join(ARC_EVAL_DIR, "*.json"))):
        with open(path) as handle:
            task = json.load(handle)
        if len(task["test"]) == 1 and lo < _max_side(task) <= hi:
            eligible.append((os.path.basename(path)[:-5], task))
    random.Random(0).shuffle(eligible)
    if len(eligible) < n_valid + n_test:
        raise SystemExit(f"{len(eligible)} eligible tasks, need {n_valid + n_test}")
    os.makedirs(ARC_OUT_DIR, exist_ok=True)
    out = {}
    for split, chunk in (("val", eligible[:n_valid]), ("test", eligible[n_valid:n_valid + n_test])):
        path = os.path.join(ARC_OUT_DIR, f"arc_{tag}_{split}_v1.pkl")
        with open(path, "wb") as handle:
            pickle.dump([relabel_task(name, t) if args.relabel else {"train": t["train"], "test": t["test"]}
                         for name, t in chunk], handle, protocol=4)
        out[split] = {"file": os.path.relpath(path, REPO_ROOT), "sha256": sha256(path),
                      "tasks": [name for name, _ in chunk]}
    out["seed_cache_tag"] = f"arcsplit-{out['val']['sha256'][:8]}-{out['test']['sha256'][:8]}-v1"
    out["rule"] = (f"ARC-800 evaluation tasks with one test pair and largest grid side in ({lo}, {hi}], "
                   f"random.Random(0) shuffle, {n_valid} validation / {n_test} test"
                   + (", each task under a fixed colour permutation (0 kept) and dihedral transform "
                      "seeded by its name" if args.relabel else "")
                   + " (experimental_plan_copilot_crossover.md)")
    out["eligible"] = len(eligible)
    with open(os.path.join(ARC_OUT_DIR, f"arc_{tag}_v1_manifest.json"), "w") as handle:
        json.dump(out, handle, indent=1)
    print(f"{len(eligible)} eligible; wrote {out['val']['file']} and {out['test']['file']}; "
          f"seed_cache_tag {out['seed_cache_tag']}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results_root", default=DEFAULT_RESULTS_ROOT)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("drop-pool")
    audit = sub.add_parser("drop-audit")
    audit.add_argument("--threshold", type=float, default=0.5)
    audit.add_argument("--concurrency", type=int, default=16)
    audit.add_argument("--max_credits", type=float, default=1500.0)
    build = sub.add_parser("drop-build")
    build.add_argument("--threshold", type=float, default=0.5)
    arc = sub.add_parser("arc-build")
    arc.add_argument("--tier", type=int, default=1, choices=[1, 2])
    arc.add_argument("--relabel", action="store_true",
                     help="fixed per-task colour permutation and dihedral transform (v2)")
    args = parser.parse_args()
    return {"drop-pool": cmd_drop_pool, "drop-audit": cmd_drop_audit, "drop-build": cmd_drop_build,
            "arc-build": cmd_arc_build}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
