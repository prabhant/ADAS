#!/bin/bash
# Submit a named batch and record every job id, so it can be inspected after a
# dropped connection with experiments/slurm/status.sh.
#
#   bash experiments/slurm/submit_batch.sh batch1b
#
# Refuses to resubmit a batch: doing so after a reconnect would double the cost.
# Never uses --export: jobs configure themselves, and parameters are positional.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"
mkdir -p experiments/results/_slurm

NAME="${1:?usage: submit_batch.sh <batch name>}"
BATCH="experiments/results/_slurm/${NAME}.tsv"
if [[ -s "$BATCH" && "${FORCE:-0}" != "1" ]]; then
    echo "$NAME was already submitted (see $BATCH); set FORCE=1 to submit again" >&2
    exit 1
fi

[[ -z "$(git status --porcelain -- _mgsm _mmlu _drop _arc experiments/adas_ext experiments/analysis \
          experiments/serving experiments/slurm experiments/config experiments/env experiments/tests \
          experiments/local)" ]] \
    || { echo "commit code changes first: results must map to a commit" >&2; exit 1; }
COMMIT="$(git rev-parse --short HEAD)"

submit() {
    local label="$1"; shift
    local jid
    jid="$(sbatch --parsable "$@" 2>/dev/null | cut -d';' -f1)"
    [[ -n "$jid" ]] || { echo "submission of $label failed" >&2; exit 1; }
    printf '%s\t%s\n' "$label" "$jid" >> "$BATCH"
    printf '  %-16s %s\n' "$label" "$jid"
}

: > "$BATCH"
echo "submitting $NAME at commit $COMMIT"
case "$NAME" in
    batch1b)
        # Batch 1 again, for what failed or was lost; see RUNLOG.md.
        submit e2e_cpu        experiments/slurm/sanity/07_e2e_cpu.slurm
        submit stage0_smoke   experiments/slurm/stage0_smoke.slurm
        submit designers_1gpu --array=0-4 experiments/slurm/screen_designers.slurm 1gpu
        submit designers_2gpu --gpus=2 --cpus-per-task=32 --time=01:30:00 --array=0-3 \
                              experiments/slurm/screen_designers.slurm 2gpu
        ;;
    batch1c)
        # The two designers batch1b could not serve: nemotron-super (engine-ready
        # timeout during a 14-min load) and mixtral (chat template rejects system).
        submit designers_2gpu --gpus=2 --cpus-per-task=32 --time=01:30:00 --array=1,3 \
                              experiments/slurm/screen_designers.slurm 2gpu
        ;;
    batch2)
        # Production Stage 0.5 baseline for the campaign worker on MMLU (cell index 8).
        submit mmlu_baseline  --array=8 experiments/slurm/stage05_baselines.slurm 0.5
        ;;
    batch3)
        # Re-measure with the broader MMLU answer extractor; e2e covers the shared seed cache.
        submit e2e_cpu        experiments/slurm/sanity/07_e2e_cpu.slurm
        submit mmlu_baseline  --array=8 experiments/slurm/stage05_baselines.slurm 0.5
        ;;
    batch4)
        # Panel prerequisites: e2e (evaluation deadline/resume) and the shared seed archive.
        submit e2e_cpu        experiments/slurm/sanity/07_e2e_cpu.slurm
        submit panel_seeds    --array=0 experiments/slurm/stage05_baselines.slurm panel
        ;;
    batch6)
        # Text-coerced worker fields and "D, text" answers: re-measure everything they touch.
        submit e2e_cpu        experiments/slurm/sanity/07_e2e_cpu.slurm
        submit mmlu_baseline  --array=8 experiments/slurm/stage05_baselines.slurm 0.5
        submit panel_seeds    --array=0 experiments/slurm/stage05_baselines.slurm panel
        ;;
    batch7)
        # Finish the panel: four cells stopped early (context/output caps); gpt-oss-20b
        # only retries one failed test. Plus the MGSM worker screen for the next task.
        submit e2e_cpu          experiments/slurm/sanity/07_e2e_cpu.slurm
        # Nothing below starts unless the e2e test of the new evaluation code passes.
        after="--dependency=afterok:$(awk -F'\t' '$1 == "e2e_cpu" {print $2}' "$BATCH")"
        submit resume_1gpu      "$after" --array=1,3,5 --gpus=2 --cpus-per-task=32 \
                                experiments/slurm/stage2_main.slurm panel
        submit resume_2gpu      "$after" --array=7,8 --gpus=3 --cpus-per-task=48 \
                                experiments/slurm/stage2_main.slurm panel
        submit mgsm_screen      "$after" --array=0-4 experiments/slurm/stage05_baselines.slurm mgsm_screen
        ;;
    batch8)
        # MGSM panel: production CoT baseline for the worker first, then the 8 designers.
        python3 -c "
import glob, json, sys
paths = glob.glob('experiments/results/_seed_cache/Qwen_Qwen3-30B-A3B__mgsm__valid128__shuffle0__rep1__*.json')
sys.exit(0 if paths and len(json.load(open(paths[0]))) == 7 else 1)" \
            || { echo "MGSM seed archive for qwen3-30b-a3b missing or incomplete" >&2; rm -f "$BATCH"; exit 1; }
        submit mgsm_baseline    --array=9 experiments/slurm/stage05_baselines.slurm 0.5
        after="--dependency=afterok:$(awk -F'\t' '$1 == "mgsm_baseline" {print $2}' "$BATCH")"
        submit designers_1gpu   "$after" --array=0-4 --gpus=2 --cpus-per-task=32 \
                                experiments/slurm/stage2_main.slurm panel_mgsm
        submit designers_2gpu   "$after" --array=5-7 --gpus=3 --cpus-per-task=48 \
                                experiments/slurm/stage2_main.slurm panel_mgsm
        ;;
    batch9)
        # DROP ported: e2e now runs for MGSM and DROP; the DROP worker screen waits for it.
        submit e2e_cpu          experiments/slurm/sanity/07_e2e_cpu.slurm
        after="--dependency=afterok:$(awk -F'\t' '$1 == "e2e_cpu" {print $2}' "$BATCH")"
        submit drop_screen      "$after" --array=0-4 experiments/slurm/stage05_baselines.slurm drop_screen
        ;;
    batch10)
        # Finish the MGSM panel's test evaluation (all four searches are complete):
        # qwen3-30b-a3b 2, qwen3.5-27b 3, gpt-oss-120b 5, nemotron-super 6. Their
        # missing and timed-out test runs get deadline-aware, per-design caps.
        # Evaluation only, so the worker's one GPU suffices.
        submit e2e_cpu          experiments/slurm/sanity/07_e2e_cpu.slurm
        after="--dependency=afterok:$(awk -F'\t' '$1 == "e2e_cpu" {print $2}' "$BATCH")"
        submit mgsm_tests       "$after" --array=2,3,5,6 --gpus=1 --cpus-per-task=16 --time=36:00:00 \
                                experiments/slurm/stage2_main.slurm panel_mgsm
        ;;
    batch11)
        # ARC ported: e2e now covers mgsm, drop and arc; the ARC worker screen (the
        # 5 ARC seeds on 5 workers, 20 tasks x 5 runs) waits for it.
        submit e2e_cpu          experiments/slurm/sanity/07_e2e_cpu.slurm
        after="--dependency=afterok:$(awk -F'\t' '$1 == "e2e_cpu" {print $2}' "$BATCH")"
        submit arc_screen       "$after" --array=0-4 experiments/slurm/stage05_baselines.slurm arc_screen
        ;;
    batch12)
        # ARC screen of the three reasoning workers, reasoning natively (their own
        # channel, JSON only for the agent's fields). Full-length reasoning on 2,000
        # calls per worker: hours, not minutes. Finished seeds are cached as they
        # complete, so a job that runs out of time resumes when resubmitted.
        submit e2e_cpu          experiments/slurm/sanity/07_e2e_cpu.slurm
        after="--dependency=afterok:$(awk -F'\t' '$1 == "e2e_cpu" {print $2}' "$BATCH")"
        submit arc_screen_r     "$after" --array=0-2 --time=24:00:00 \
                                experiments/slurm/stage05_baselines.slurm arc_screen_r
        ;;
    batch13)
        # ARC designer panel with Phi-4 as worker: production CoT baseline first
        # (20 tasks x 5, the number informed designers are told), then 3 designers.
        python3 -c "
import json, sys
d = json.load(open('experiments/results/_seed_cache/microsoft_phi-4__arc__valid20__shuffle0__rep5__None.json'))
sys.exit(0 if len(d) == 5 else 1)" \
            || { echo "Phi-4 ARC seed archive missing or incomplete" >&2; rm -f "$BATCH"; exit 1; }
        submit arc_baseline     --array=10 experiments/slurm/stage05_baselines.slurm 0.5
        after="--dependency=afterok:$(awk -F'\t' '$1 == "arc_baseline" {print $2}' "$BATCH")"
        submit designers_1gpu   "$after" --array=0 --gpus=2 --cpus-per-task=32 \
                                experiments/slurm/stage2_main.slurm panel_arc
        submit designers_2gpu   "$after" --array=1-2 --gpus=3 --cpus-per-task=48 \
                                experiments/slurm/stage2_main.slurm panel_arc
        ;;
    batch14)
        # DROP designer panel with Mistral-7B as worker: production CoT baseline first
        # (128 x 5, the F1 informed designers are told), then 3 designers.
        python3 -c "
import json, sys
d = json.load(open('experiments/results/_seed_cache/mistralai_Mistral-7B-Instruct-v0.2__drop__valid128__shuffle0__rep1__None.json'))
sys.exit(0 if len(d) == 7 else 1)" \
            || { echo "Mistral-7B DROP seed archive missing or incomplete" >&2; rm -f "$BATCH"; exit 1; }
        submit drop_baseline    --array=11 experiments/slurm/stage05_baselines.slurm 0.5
        after="--dependency=afterok:$(awk -F'\t' '$1 == "drop_baseline" {print $2}' "$BATCH")"
        submit designers_1gpu   "$after" --array=0 --gpus=2 --cpus-per-task=32 \
                                experiments/slurm/stage2_main.slurm panel_drop
        submit designers_2gpu   "$after" --array=1-2 --gpus=3 --cpus-per-task=48 \
                                experiments/slurm/stage2_main.slurm panel_drop
        ;;
    batch15)
        # Reviewer controls (see RUNLOG 2026-11-09). All wait for the e2e test of the
        # merge fix and the new conditions.
        #   A: CoT, format-CoT and Qwen3.5-27B's selected DROP design re-run side by side
        #      on Mistral-7B's 800 DROP test questions (controls:0), and the worker-free
        #      check of every DROP panel design (CPU).
        #   B: Qwen3-30B-A3B reasoning natively on MGSM: the 7 seeds on validation and
        #      test (controls:1, hours of long replies) and CoT at 128 x 5 (controls:2).
        #   C: pmg_qwen3.5-35b-a3b_a again with a blind, stock-format designer (panel_mgsm:8).
        python3 -c "
import json, os, sys
d = json.load(open('experiments/results/_seed_cache/Qwen_Qwen3-30B-A3B__mgsm__valid128__shuffle0__rep1__None.json'))
cells = ['pdr_gpt-oss-120b_a', 'pdr_qwen3.5-27b_a', 'pdr_qwen3.5-35b-a3b_a']
ok = len(d) == 7 and all(os.path.exists(f'experiments/results/{c}/{c}_run_archive_evaluate.json') for c in cells)
sys.exit(0 if ok else 1)" \
            || { echo "MGSM seed archive or a DROP panel evaluation is missing" >&2; rm -f "$BATCH"; exit 1; }
        submit e2e_cpu          experiments/slurm/sanity/07_e2e_cpu.slurm
        after="--dependency=afterok:$(awk -F'\t' '$1 == "e2e_cpu" {print $2}' "$BATCH")"
        submit controls         "$after" --array=0,2 experiments/slurm/stage05_baselines.slurm controls
        submit native_seeds     "$after" --array=1 --time=24:00:00 \
                                experiments/slurm/stage05_baselines.slurm controls
        submit worker_free      "$after" experiments/slurm/worker_free.slurm drop \
                                pdr_gpt-oss-120b_a pdr_qwen3.5-27b_a pdr_qwen3.5-35b-a3b_a
        submit stock_designer   "$after" --array=8 --gpus=3 --cpus-per-task=48 \
                                experiments/slurm/stage2_main.slurm panel_mgsm
        ;;
    batch15)
        # Reviewer controls, each against a finished panel (findings.md, "Reviewer controls").
        #   A1 controls:0  format-CoT vs CoT vs the selected design, Mistral-7B, DROP test (1 GPU)
        #   A2 worker_free the DROP panel's designs re-run with an empty stub worker (genoa)
        #   B  controls:1-2 Qwen3-30B-A3B reasoning natively on MGSM: seeds, CoT 128 x 5 (1 GPU)
        #   C  panel_mgsm:8 blind designer, stock reply format (3 GPU, like its twin index 7)
        python3 -c "
import json, sys
need = {
    'experiments/results/_seed_cache/Qwen_Qwen3-30B-A3B__mgsm__valid128__shuffle0__rep1__None.json': 7,
}
for path, n in need.items():
    if len(json.load(open(path))) != n:
        sys.exit(f'{path} incomplete')
for cell in ('pdr_qwen3.5-27b_a', 'pdr_gpt-oss-120b_a', 'pdr_qwen3.5-35b-a3b_a'):
    ev = json.load(open(f'experiments/results/{cell}/{cell}_run_archive_evaluate.json'))
    if len(ev) != 37 or any('test_per_question' not in e for e in ev):
        sys.exit(f'{cell} test evaluation incomplete')" \
            || { echo "batch15 inputs missing: MGSM seed archive or a finished DROP panel cell" >&2; rm -f "$BATCH"; exit 1; }
        submit e2e_cpu          experiments/slurm/sanity/07_e2e_cpu.slurm
        after="--dependency=afterok:$(awk -F'\t' '$1 == "e2e_cpu" {print $2}' "$BATCH")"
        submit worker_free      "$after" experiments/slurm/worker_free.slurm drop \
                                pdr_gpt-oss-120b_a pdr_qwen3.5-27b_a pdr_qwen3.5-35b-a3b_a
        submit formatcot_drop   "$after" --array=0 experiments/slurm/stage05_baselines.slurm controls
        # Full-length native reasoning over 7 seeds x 928 questions: hours, not minutes.
        submit native_mgsm      "$after" --array=1-2 --time=24:00:00 \
                                experiments/slurm/stage05_baselines.slurm controls
        submit stock_designer   "$after" --array=8 --gpus=3 --cpus-per-task=48 \
                                experiments/slurm/stage2_main.slurm panel_mgsm
        ;;
    batch5)
        # The designer panel. Refuses to start without what every cell needs.
        [[ -f experiments/results/s05_cot_mmlu_mistral-7b/cot_baseline.json ]] \
            || { echo "MMLU baseline missing: inspect batch3 first" >&2; rm -f "$BATCH"; exit 1; }
        # A failed seed run leaves a partial cache, so count the seeds, not the file.
        python3 -c "
import glob, json, sys
paths = glob.glob('experiments/results/_seed_cache/*__mmlu__valid128__shuffle0__rep1__*.json')
sys.exit(0 if paths and len(json.load(open(paths[0]))) == 7 else 1)" \
            || { echo "shared seed archive missing or incomplete: inspect the seed job first" >&2; rm -f "$BATCH"; exit 1; }
        submit designers_1gpu --array=1-5 --gpus=2 --cpus-per-task=32 \
                              experiments/slurm/stage2_main.slurm panel
        submit designers_2gpu --array=6-8 --gpus=3 --cpus-per-task=48 \
                              experiments/slurm/stage2_main.slurm panel
        ;;
    *)
        echo "unknown batch '$NAME'" >&2; rm -f "$BATCH"; exit 1 ;;
esac

{
    echo
    echo "### $(date '+%Y-%m-%d %H:%M') - $NAME submitted at commit $COMMIT"
    echo
    echo '```'
    cat "$BATCH"
    echo '```'
    echo
    echo "Inspect with: bash experiments/slurm/status.sh"
} >> RUNLOG.md
echo "recorded in $BATCH and RUNLOG.md"
