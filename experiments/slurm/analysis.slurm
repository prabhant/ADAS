#!/bin/bash
#SBATCH --job-name=adas_analysis
#SBATCH --partition=genoa
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --time=04:00:00
#SBATCH --output=experiments/results/_slurm/analysis_%j.out
#SBATCH --error=experiments/results/_slurm/analysis_%j.err

# Analysis: CPU only, genoa partition.
#
# Every measurement layer consumes artifacts already written by the searches, so
# nothing here loads a model and the whole analysis re-runs for free whenever a
# measure is revised. genoa bills at SBU weight 1.0 against gpu_h100's 192, which
# makes iterating on the analysis effectively costless -- the reason the layers
# were designed to be post-hoc in the first place.
#
# The judge- and embedding-backed layers (thought-code alignment, Layer 3 prompt
# semantics) need a GPU and are therefore opt-in, not run here.

set -euo pipefail

source "$SLURM_SUBMIT_DIR/experiments/slurm/_common.sh"
activate_env

FIGURE_DIR="${FIGURE_DIR:-$RESULTS_ROOT/_figures}"
AGGREGATE_PATH="$RESULTS_ROOT/_aggregate/campaign.json"
mkdir -p "$FIGURE_DIR" "$RESULTS_ROOT/_aggregate"

python - <<'PYTHON'
import json
import os
import sys

sys.path.insert(0, os.environ["REPO_ROOT"])

import yaml

from experiments.analysis import aggregate as agg
from experiments.analysis import figures
from experiments.analysis.attribution import (
    attribution_table, build_design_table, group_by_worker, variance_check,
)
from experiments.analysis.contamination import scan_archive, prior_archive_overlap
from experiments.analysis.distances import structural_distance
from experiments.analysis.lineage import build_lineage

repo_root = os.environ["REPO_ROOT"]
results_root = os.environ["RESULTS_ROOT"]
figure_dir = os.environ["FIGURE_DIR"]
aggregate_path = os.path.join(results_root, "_aggregate", "campaign.json")

with open(os.path.join(repo_root, "experiments", "config", "cells.yaml")) as handle:
    cells_config = yaml.safe_load(handle)

# Load seed agents across all campaign domains so novelty is measured against
# every domain's own seeds rather than MGSM seeds alone.
import glob
import importlib.util

seed_codes = []
for dom in ("mgsm", "mmlu", "drop", "gpqa", "arc"):
    prompt_path = os.path.join(repo_root, f"_{dom}", f"{dom}_prompt.py")
    if not os.path.exists(prompt_path):
        continue
    spec = importlib.util.spec_from_file_location(f"_analysis_seeds_{dom}", prompt_path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, os.path.dirname(prompt_path))
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(os.path.dirname(prompt_path))
    seed_codes.extend(entry["code"] for entry in mod.get_init_archive() if entry.get("code"))
seed_codes = list(dict.fromkeys(seed_codes))
print(f"{len(seed_codes)} unique seed agents loaded across domains as the novelty reference")

payload = agg.aggregate(results_root, seed_codes, cells_config, aggregate_path)
print(f"aggregated {len(payload['cells'])} cells -> {aggregate_path}")

for cell in payload["cells"]:
    if cell["degenerate"]["is_degenerate"]:
        # Kept and reported. A meta model that cannot produce working code is a
        # result about that model, not a run to be quietly dropped.
        print(f"  DEGENERATE {cell['cell_id']}: {'; '.join(cell['degenerate']['reasons'])}")

campaign = agg.load_campaign(results_root, cells_config)
all_designs = [entry for archive in campaign.values() for entry in archive]
design_rows = build_design_table(all_designs)

# Attribution is fitted per worker tier and never pooled: the complexity that
# suits a 4B worker is probably not the one that suits a 27B worker.
# Build lineage per cell so unrelated runs are never linked as parent -> child,
# and offset indices so rows_by_index stays aligned even if a design fails to parse.
stats = agg.fit_pooled_stats(campaign, seed_codes,
                             os.path.join(results_root, agg.POOLED_STATS_FILENAME))
attribution = {}
for worker, rows in group_by_worker(design_rows).items():
    check = variance_check(rows)
    if not check["usable"]:
        print(f"  skipping attribution for {worker}: fitness range {check['range']:.3f}")
        attribution[worker] = {"skipped": check}
        continue
    combined_lineage = []
    rows_by_index = {}
    offset = 0
    for cell_id, archive in sorted(campaign.items()):
        cell_designs = [e for e in archive if (e.get("worker_model") or "unknown") == worker and e.get("code")]
        if not cell_designs:
            continue
        cell_lineage = build_lineage(cell_designs, lambda a, b: agg._safe_structural(a, b, stats))
        for local_i, entry in enumerate(cell_designs):
            parsed_rows = build_design_table([entry])
            if parsed_rows:
                rows_by_index[offset + local_i] = parsed_rows[0]
        for node in cell_lineage:
            shifted = dict(node, index=node["index"] + offset)
            shifted["parents"] = [dict(p, index=p["index"] + offset) for p in node.get("parents", [])]
            combined_lineage.append(shifted)
        offset += len(cell_designs)
    attribution[worker] = {
        "variance": check,
        "table": attribution_table(rows, combined_lineage, rows_by_index),
    }

with open(os.path.join(results_root, "_aggregate", "attribution.json"), "w") as handle:
    json.dump(attribution, handle, indent=2, default=str)

# Contamination stays cheap: name and description matching against published
# architectures, plus collisions with the prior archives shipped in results/.
contamination = {
    cell_id: {
        "published_match": scan_archive(archive),
        "prior_archive_overlap": prior_archive_overlap(archive, os.path.join(repo_root, "results")),
    }
    for cell_id, archive in campaign.items()
}
with open(os.path.join(results_root, "_aggregate", "contamination.json"), "w") as handle:
    json.dump(contamination, handle, indent=2, default=str)

signatures = agg.designer_signatures(results_root, seed_codes, cells_config)
with open(os.path.join(results_root, "_aggregate", "designer_signatures.json"), "w") as handle:
    json.dump(signatures, handle, indent=2, default=str)

# The failure taxonomy is a result in its own right, not just telemetry: a weak
# meta model failing on JSON formatting is a different claim from one failing on
# semantics. Sum across part*_budget_summary.json when a cell resumed across jobs.
failure_histograms = {}
for cell in payload["cells"]:
    cell_id = cell["cell_id"]
    hist = {}
    for path in sorted(glob.glob(os.path.join(results_root, cell_id, cell_id, "*budget_summary.json"))):
        with open(path) as handle:
            for k, v in (json.load(handle).get("failure_histogram") or {}).items():
                hist[k] = hist.get(k, 0) + int(v)
    failure_histograms[cell_id] = hist

written = figures.render_all(
    aggregate_path, figure_dir,
    design_rows=design_rows,
    signatures=signatures,
    failure_histograms=failure_histograms,
    crosseval_rows=agg.crosseval_matrix(results_root),
)
print("figures written:")
for path in written:
    print(f"  {path}")
PYTHON

echo "analysis complete: $FIGURE_DIR"
