#!/bin/bash
#SBATCH --job-name=adas_s05_baseline
#SBATCH --partition=gpu_h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus=1
#SBATCH --time=04:00:00
#SBATCH --array=0-7
#SBATCH --output=experiments/results/_slurm/s05_baseline_%A_%a.out
#SBATCH --error=experiments/results/_slurm/s05_baseline_%A_%a.err

# Stage 0.5: the worker measured alone, with and without chain-of-thought.
#
# Blocks every later phase, for two separate reasons:
#
#   1. The solo-CoT number is what the informed meta agent is told its worker
#      already achieves. Without it the "informed" condition is informed minus
#      the one fact that matters, and the Stage 1b informed/blind contrast
#      measures nothing. _common.sh now refuses to start a search when the
#      baseline is missing rather than degrading quietly.
#   2. The bare-model number is the floor for Q1 and the leftmost point of the
#      Pareto front. A searched agent that does not beat it is not evidence of
#      anything.
#
# No search and no meta model: only the worker is served, and every Stage 0.5
# worker is tensor-parallel 1, so this is a one-GPU job and the eight cells run
# as a single array.
#
#   sbatch --array=0-7 experiments/slurm/stage05_baselines.slurm
#   sbatch --array=0-14 experiments/slurm/stage05_baselines.slurm 0.5s
#   sbatch --array=0-2 experiments/slurm/stage05_baselines.slurm controls

set -euo pipefail

source "$SLURM_SUBMIT_DIR/experiments/slurm/_common.sh"
load_gpu_modules
activate_env

# Positional, not --export: Snellius does not export the submitting shell, and
# --export=ALL copies whatever happens to be set there.
STAGE="${1:-0.5}"
load_cell "stage_index=${STAGE}:${SLURM_ARRAY_TASK_ID}"

case "${CELL_CONDITION:-}" in
    bare_model|solo_cot|seed_eval|test_archive) ;;
    seed_test)
        # Seeds on validation and test with no designer: a search must not start.
        [[ "${N_GENERATION:-}" == "0" ]] \
            || { echo "seed_test cell $CELL_ID needs n_generation 0 (has ${N_GENERATION:-unset})" >&2; exit 1; } ;;
    *)
        echo "cell $CELL_ID has condition '${CELL_CONDITION:-none}', expected bare_model, solo_cot," \
             "seed_eval, seed_test or test_archive" >&2
        exit 1 ;;
esac

# Nothing here reads a baseline, and requiring one would deadlock: this is the
# stage that produces them.
export ALLOW_MISSING_BASELINE=1

# Worker only. Passing an empty META_MODEL stops launch_vllm.sh starting a
# second server, and the meta URL is pointed at the worker so the argument list
# stays uniform.
META_MODEL="" source "$REPO_ROOT/experiments/serving/launch_vllm.sh"
export ADAS_META_BASE_URL="$ADAS_WORKER_BASE_URL"

[[ "$CELL_CONDITION" == "test_archive" ]] && prepare_test_archive

run_search

out="$RESULTS_ROOT/$CELL_ID/cot_baseline.json"
if [[ "$CELL_CONDITION" == "solo_cot" ]]; then
    [[ -f "$out" ]] || { echo "solo_cot cell produced no $out" >&2; exit 1; }
    python -c "
import json, sys
d = json.load(open(sys.argv[1]))
print(f\"  {d['name']} on {d['worker_model']}: {d['accuracy']:.4f}  ({d['fitness']})\")
" "$out"
fi

echo "stage 0.5 cell $CELL_ID complete"
