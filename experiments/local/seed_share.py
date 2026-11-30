"""Share one worker's seed test results with crossover searches that have not started testing.

The lean test re-tests the same seed agents on the same test questions in every search
cell of a worker. Under the shared account pace that re-testing was about a third of the
remaining work, so (experimental_plan_copilot_crossover.md, Amendment 3) each worker's
seeds are tested once, and their results are copied into the evaluation file of every
search of that worker before its test phase begins. ``evaluate()`` in _drop/ and
_arc/search.py reads that file once, matches entries by archive position, and skips any
position that already has a test result, so the search then tests only its own designs.

    python experiments/local/seed_share.py            # one pass
    python experiments/local/seed_share.py --every 300

A recipient is written only while its search has not entered the test phase (no
``current_gen:`` line in its latest search log) and its evaluation file is absent or holds
only shared seed entries; every write is atomic. Copied entries carry ``seed_shared_from``.
"""

import argparse
import copy
import glob
import json
import os
import time
from typing import Dict, List, Optional

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_RESULTS_ROOT = os.environ.get("ADAS_COPILOT_RESULTS_ROOT",
                                      os.path.join(REPO_ROOT, "experiments", "results_copilot"))

# Per worker and split: cells whose seed test results can be used, in order of preference,
# and the search cells that receive them.
GROUPS = {
    "drop:gpt-6-luna": {
        "donors": ["cpx_dseedtest_drophard_gpt-6-luna", "cpx_d_gpt-6-luna_for_gpt-6-luna_a",
                   "cpx_d_gpt-6-luna_for_gpt-6-luna_b", "cpx_drandom_drophard_gpt-6-luna"],
        "recipients": ["cpx_d_*_for_gpt-6-luna_*", "cpx_drandom_drophard_gpt-6-luna"],
    },
    "drop:claude-sonnet-5.5": {
        "donors": ["cpx_dseedtest_drophard_claude-sonnet-5.5"],
        "recipients": ["cpx_d_*_for_claude-sonnet-5.5_*"],
    },
    "arc:gpt-6-luna": {
        "donors": ["cpx_aseedtest_archard_gpt-6-luna"],
        "recipients": ["cpx_a_*_for_gpt-6-luna_*", "cpx_arandom_archard_gpt-6-luna"],
    },
    # Experiment C4 (DROP-hard v2 balanced crossover, n=4 replicates per cell).
    "drop_v2:gpt-6-luna": {
        "donors": ["cpr_c4_dseedtest_gpt-6-luna"],
        "recipients": ["cpr_c4_d_*_for_gpt-6-luna_*", "cpr_c4_drandom_gpt-6-luna"],
    },
    "drop_v2:gpt-6.1-sol": {
        "donors": ["cpr_c4_dseedtest_gpt-6.1-sol"],
        "recipients": ["cpr_c4_d_*_for_gpt-6.1-sol_*", "cpr_c4_drandom_gpt-6.1-sol"],
    },
    "drop_v2:claude-sonnet-5.5": {
        "donors": ["cpr_c4_dseedtest_claude-sonnet-5.5"],
        "recipients": ["cpr_c4_d_*_for_claude-sonnet-5.5_*", "cpr_c4_drandom_claude-sonnet-5.5"],
    },
}


def load(path: str):
    try:
        with open(path) as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return None


def eval_path(root: str, cell: str) -> str:
    return os.path.join(root, cell, f"{cell}_run_archive_evaluate.json")


def in_test_phase(root: str, cell: str) -> bool:
    logs = sorted(glob.glob(os.path.join(root, cell, "runner_logs", "search_*.log")))
    if not logs:
        return False
    with open(logs[-1], errors="replace") as handle:
        return any("current_gen:" in line for line in handle)


def donor_results(root: str, donors: List[str]) -> Dict[str, dict]:
    """Seed name -> (entry, donor cell), the first donor with a clean test result."""
    out: Dict[str, dict] = {}
    for donor in donors:
        for entry in load(eval_path(root, donor)) or []:
            name = entry.get("name")
            if (entry.get("generation") == "initial" and entry.get("test_per_question")
                    and not entry.get("test_error") and name not in out):
                out[name] = {"entry": entry, "donor": donor}
    return out


def share(root: str, group: str, spec: dict, dry_run: bool = False) -> List[str]:
    results = donor_results(root, spec["donors"])
    done = []
    cells = sorted({os.path.basename(p) for pattern in spec["recipients"]
                    for p in glob.glob(os.path.join(root, pattern)) if os.path.isdir(p)})
    for cell in cells:
        if cell in spec["donors"] or in_test_phase(root, cell):
            continue
        archive = load(os.path.join(root, cell, f"{cell}_run_archive.json"))
        if not archive:
            continue
        existing = load(eval_path(root, cell))
        if existing and not all(e.get("seed_shared_from") for e in existing):
            continue
        prefix = []
        for entry in archive:
            if entry.get("generation") != "initial" or entry.get("name") not in results:
                break
            hit = results[entry["name"]]
            shared = copy.deepcopy(hit["entry"])
            shared["seed_shared_from"] = hit["donor"]
            prefix.append(shared)
        if len(prefix) <= len(existing or []):
            continue
        if not dry_run:
            path = eval_path(root, cell)
            tmp = f"{path}.{os.getpid()}.tmp"
            with open(tmp, "w") as handle:
                json.dump(prefix, handle, indent=4)
            os.replace(tmp, path)
        done.append(f"{group}: {cell} <- {len(prefix)} seeds")
    return done


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results_root", default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--every", type=float, default=0.0, help="repeat every N seconds")
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()
    while True:
        for group, spec in GROUPS.items():
            for line in share(args.results_root, group, spec, args.dry_run):
                print(f"{time.strftime('%H:%M:%S')} {line}", flush=True)
        if not args.every:
            return 0
        time.sleep(args.every)


if __name__ == "__main__":
    raise SystemExit(main())
