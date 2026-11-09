#!/bin/bash
#SBATCH --job-name=adas_worker_free
#SBATCH --partition=genoa
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --time=12:00:00
#SBATCH --output=experiments/results/_slurm/worker_free_%j.out
#SBATCH --error=experiments/results/_slurm/worker_free_%j.err

# Worker-free check: re-run every design of finished cells against a stub worker
# that answers every field with an empty string, through the production test path.
# What a design still scores, its own code answered. CPU only, no model.
#
#   sbatch experiments/slurm/worker_free.slurm drop pdr_gpt-oss-120b_a pdr_qwen3.5-27b_a

set -euo pipefail

source "$SLURM_SUBMIT_DIR/experiments/slurm/_common.sh"
activate_env

DOMAIN_ARG="${1:?usage: worker_free.slurm <domain> <cell>...}"
shift
python -m experiments.analysis.worker_free_check --domain "$DOMAIN_ARG" "$@"
