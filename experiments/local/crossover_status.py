"""Per-cell health for the crossover study: calls, filtered replies, errors, credits.

    python experiments/local/crossover_status.py [glob ...]     # default: cpx_*

A reply Copilot's content filter withheld is a ledger error starting with
``content_filter`` (copilot_gateway.withheld_by_filter); the plan's Amendment 1 stops a
Claude worker or designer whose share of them exceeds 5%.
"""

import argparse
import collections
import fnmatch
import glob
import json
import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_RESULTS_ROOT = os.environ.get("ADAS_COPILOT_RESULTS_ROOT",
                                      os.path.join(REPO_ROOT, "experiments", "results_copilot"))


def cell_stats(path: str) -> dict:
    roles = collections.defaultdict(collections.Counter)
    credits = 0.0
    with open(path) as handle:
        for line in handle:
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            credits += entry.get("credits_charged") or 0.0
            error = str(entry.get("error") or "")
            finishes = entry.get("finish_reasons") or [""]
            withheld = not error and finishes[-1] == "content_filter" and not entry.get("output_tokens")
            kind = ("ok" if not error and not withheld else "filtered"
                    if withheld or error.startswith("content_filter")
                    else "rate_limit" if error.startswith("rate_limit") else "timeout"
                    if error.startswith("timeout") else "other")
            roles[(entry.get("role"), entry.get("model"))][kind] += 1
    return {"credits": credits, "roles": roles}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("patterns", nargs="*", default=["cpx_*"])
    parser.add_argument("--results_root", default=DEFAULT_RESULTS_ROOT)
    args = parser.parse_args()
    total = 0.0
    for path in sorted(glob.glob(os.path.join(args.results_root, "*", "copilot_ledger.jsonl"))):
        cell = os.path.basename(os.path.dirname(path))
        if not any(fnmatch.fnmatch(cell, p) for p in args.patterns):
            continue
        stats = cell_stats(path)
        total += stats["credits"]
        done = os.path.exists(os.path.join(os.path.dirname(path), ".cell_done.json"))
        halted = os.path.exists(os.path.join(os.path.dirname(path), "GATEWAY_HALTED.json"))
        state = "done" if done else "HALTED" if halted else "-"
        print(f"{cell:58s} {state:6s} {stats['credits']:9.1f} cr")
        for (role, model), counts in sorted(stats["roles"].items(), key=lambda kv: str(kv[0])):
            n = sum(counts.values())
            share = 100.0 * counts["filtered"] / n if n else 0.0
            print(f"    {role:7s} {model:20s} calls {n:6d}  ok {counts['ok']:6d}  filtered {counts['filtered']:5d} "
                  f"({share:4.1f}%)  rate-limited {counts['rate_limit']:4d}  timeout {counts['timeout']:4d}  "
                  f"other {counts['other']:4d}")
    print(f"total {total:.1f} credits")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
