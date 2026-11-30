---
title: Experimental plan for follow-up and rerun open-weight vLLM experiments
description: Pre-registered Snellius SLURM follow-up plan for open-weight vLLM models addressing audit findings, single-replicate variance, native-reasoning searches, and cost-penalized search
ms.date: 2026-11-30
ms.topic: reference
---

## Purpose and scope

A full codebase and evidence audit on 2026-11-30 identified harness bugs, analysis bugs, and missing controls in the open-weight Snellius vLLM campaign (`experiments/results/`). The code bugs (`LLMAgentBase.query` key-arrival ordering and swallowed API errors, missing `question_idx` in `call_log.jsonl`, shared `AgentSystem()` across threads, `--stock_meta_format` and `--worker_native_reasoning` parity across domains, `contamination.py` substring false positives, `designer_signature.hallucinated_apis` AST mismatch, `extract_features.py` `critic_loop` over-tagging, `aggregate.py` seed inclusion and dead degeneracy check, `analysis.slurm` hardcoded MGSM seeds and cross-cell lineage, and `crosseval.slurm` seed transfer bug) are fixed in code. This document pre-registers the **Snellius vLLM experiments** needed to close the remaining empirical gaps. Hosted Copilot SDK reruns are specified separately in [experimental_plan_rerun_copilot.md](experimental_plan_rerun_copilot.md).

## Summary of issues addressed

* **Pending Batch 15 fidelity control:** `pmg_qwen3.5-35b-a3b_stock` (blind designer with `--stock_meta_format`, allowing `reflection` and `debug_thought` fields that strict `AGENT_DESIGN_SCHEMA` rejects) has no results yet; strict-schema vs stock-format fidelity is also untested on MMLU, DROP, and ARC.
* **No native-reasoning search panels:** Batch 12 (ARC) and Batch 15 Control B (MGSM) proved that enabling `--worker_native_reasoning` dramatically raises single-call baselines (`+10.3` on MGSM CoT, `+10` to `+26` on ARC CoT), yet **every vLLM search panel ran against JSON-forced workers**. Whether ADAS search improves over native-reasoning workers remains untested on open models.
* **Single-replicate open panels (`n = 1`):** Every vLLM designer cell ran once (`_a`). Because Copilot replicates spread by 2.5 to 11.8 points, `n = 1` open-panel rankings (e.g., `Qwen3.5-35B-A3B` vs `Qwen3.5-27B` on ARC, `Qwen3.5-27B` vs `Qwen3.5-35B-A3B` on DROP, and leaderboard Spearman correlations across `n = 8` designers) cannot separate designer capability from run-to-run variance.
* **Untested cost-penalized search (Q3):** `--cost_lambda` exists in `_*/search.py`, and unpenalized open designers inflated calls up to 35–54 calls/question, yet no open-weight cell ran with `--cost_lambda > 0`.
* **Missing direct-grid controls on open ARC (Phi-4):** `gpt-oss-120b` gen 1 scored `25.0%` by asking Phi-4 for the grid directly in 1 call (above all 5 code seeds at `17.1–20.9%`), but formal frozen controls (`Direct-Grid CoT`, `Direct-Grid Sample Vote (5)`) were never run on Phi-4.
* **Cross-evaluation and post-bugfix Layer 2 / campaign analysis:** `crosseval.slurm` had a seed-transfer bug and never ran across the completed panels, `call_log.jsonl` had `question_idx = None` on all prior runs (breaking Layer 2 `dataflow_graph.py`), and `analysis.slurm` must be re-run after the `aggregate.py` / `contamination.py` / `hallucinated_apis` / `extract_features.py` fixes.

## Pre-execution gate (VR0)

Every SLURM batch follows the repository workflow (`bash experiments/slurm/submit_batch.sh <batch>`, gating all GPU jobs on `07_e2e_cpu.slurm` via `--dependency=afterok`):

1. Commit all harness, analysis, and SLURM fixes and push/pull onto Snellius.
2. Run CPU-only offline gate (`experiments/slurm/sanity/07_e2e_cpu.slurm`):
   * `experiments/tests/search_e2e.py mgsm`
   * `experiments/tests/search_e2e.py drop`
   * `experiments/tests/search_e2e.py gpqa`
   * `experiments/tests/search_e2e.py arc`
   * Verify `question_idx` is populated in `call_log.jsonl` and `dataflow_graph.agent_profile` returns `n_questions > 1`.
3. Verify `experiments/analysis/controls_report.py` runs deterministically regardless of `--only` flag.

## Experiment V1: Re-run offline post-hoc analysis on existing vLLM archives (0 GPU-hours)

* **Priority:** P0 (genoa CPU partition, ~15 min, 0 GPU-hours).
* **Protocol:** Submit `experiments/slurm/analysis.slurm` against `experiments/results/` after the bugfixes.
* **Outputs verified:**
  * Corrected `contamination.json` (word-boundary regex; eliminates 171 false-positive `program-of-thoughts` / `tree-of-thoughts` tags).
  * Corrected `designer_signatures.json` (raw-AST `hallucinated_apis` now actually detects hallucinated agent methods; fixed `critic_loop` motif counts).
  * Corrected `campaign.json` and `attribution.json` (generated-only best selection, fixed `_is_degenerate` using `n_generated + n_abandoned`, per-cell lineage, summed `part*_budget_summary.json` failure histograms).

## Experiment V2: Complete blind stock-format controls (`--stock_meta_format`)

* **Priority:** P0 (closes the open Batch 15 fidelity audit item).
* **Cells:**
  1. `pmg_qwen3.5-35b-a3b_stock` (already defined in `cells.yaml`: blind designer, `--stock_meta_format`, MGSM, `Qwen3-30B-A3B` worker, 30 gens).
  2. `par_qwen3.5-27b_stock` (blind designer, `--stock_meta_format`, ARC, `Phi-4` worker, 25 gens) to verify whether allowing `reflection` and `debug_thought` changes search quality on an unsaturated domain where ADAS actually wins.
  3. `pdr_qwen3.5-27b_stock` (blind designer, `--stock_meta_format`, DROP, `Mistral-7B` worker, 30 gens).
* **Comparison:** Paired bootstrap over test questions/tasks against the corresponding strict-schema informed panel cells (`pmg_qwen3.5-35b-a3b_a`, `par_qwen3.5-27b_a`, `pdr_qwen3.5-27b_a`) and pooled seeds.
* **Estimated compute:** ~45 H100 GPU-hours.

## Experiment V3: ARC Phi-4 frozen direct-grid controls + multi-replicate ARC and DROP searches (`n = 3`)

* **Priority:** P1 (adds run-level variance estimates to the only two open-weight domains with positive search signal).
* **Part A — ARC Phi-4 frozen controls (`test_archive`, 60 test tasks x 5 passes = 300 runs):**
  * Evaluate `_arc/arc_controls.py` (`Direct-Grid CoT`, `Bare Direct Grid`, `Format-Explicit Code CoT`, `Code Sample Vote (5)`, `Direct-Grid Sample Vote (5)`) on `Phi-4` so `Qwen3.5-35B-A3B` (`36.0%`) and `Qwen3.5-27B` (`30.3%`) are benchmarked against both direct-grid single-call and 5-sample vote controls (not only code seeds at `17.1–20.9%`).
* **Part B — Replicates `b` and `c` (`n = 3` total per cell):**
  * ARC (`Phi-4` worker, 25 gens, 20 val / 60 test x 5): `par_qwen3.5-35b-a3b_{b,c}`, `par_qwen3.5-27b_{b,c}`, `par_gpt-oss-120b_{b,c}`. Run `worker_free_check` on all 6 new cells to track whether `gpt-oss-120b` reproducibly writes a deterministic DSL or whether that was a single-run trajectory.
  * DROP (`Mistral-7B` worker, 30 gens, 128 val / 800 test): `pdr_qwen3.5-27b_{b,c}`, `pdr_qwen3.5-35b-a3b_{b,c}`. Run `worker_free_check` on all 4 new cells.
* **Statistical protocol:** Report per-replicate test scores, replicate spread/SD, and hierarchical two-stage bootstrap CIs (resampling runs and tasks/questions) alongside pooled seed baselines.
* **Estimated compute:** ~160 H100 GPU-hours (~25h per ARC cell x 6 on 2–3 GPUs, ~10h per DROP cell x 4 on 2 GPUs, ~2h for Phi-4 controls).

## Experiment V4: Native-reasoning open-weight search panels (MGSM and ARC)

* **Priority:** P1 (tests Q1 and Q4 directly during search, not only on hand-designed seeds).
* **Motivation:** Under `--worker_native_reasoning` (32k budget, `qwen3` / `nemotron_v3` reasoning parser), Batch 12 showed `Nemotron-3-Nano` on ARC still has a real +14 pt seed gain (`65%` CoT -> `79%` Debate) and `Qwen3-30B-A3B` sits at `57%` CoT (`61%` best seed), while MGSM `Qwen3-30B-A3B` reaches `90.5%` CoT (`91.5%` best seed).
* **Cells:**
  1. **Native ARC search (unsat.):** Worker = `nemotron-3-nano-30b` (`--worker_native_reasoning`, 32k budget) and `qwen3-30b-a3b` (`--worker_native_reasoning`, 32k budget); Designers = `qwen3.5-27b` and `qwen3.5-35b-a3b` (25 gens, 20 val / 60 test x 5, plus frozen native seeds + `_arc/arc_controls.py` on test). Also run a 2-replicate test on `ARC-hard v2` (`dataset/arc_hard/arc_eval12r_{val,test}_v1.pkl`, 30 val / 71 test x 2) with native `qwen3.5-27b` and `qwen3-30b-a3b` workers to bridge the open-weight and Copilot ARC-hard findings directly without public-grid memorization.
  2. **Native MGSM search (ceiling check):** Worker = `qwen3-30b-a3b` (`--worker_native_reasoning`); Designer = `qwen3.5-35b-a3b` (30 gens, 128 val / 800 test). Tests whether ADAS can break the `90.5–91.5%` native-reasoning ceiling where JSON-forced search stalled.
* **Decision rule:** Search pays on native-reasoning open models only if the validation-selected design beats both native single-call CoT and the strongest native seed on test with 95% CI > 0 and scores `0%` under `worker_free_check`.
* **Estimated compute:** ~150 H100 GPU-hours.

## Experiment V5: Cost-penalized search arm (Q3) and fixed cross-evaluation (Q5)

* **Priority:** P2 (completes pre-registered Q3 and Q5 for open models).
* **Part A — Cost-penalized search (`--cost_lambda`):**
  * ARC (`Phi-4` worker, `qwen3.5-35b-a3b` designer, which averaged 45.4 calls/task unpenalized): run `cost_lambda` in `{0.005, 0.01}` (25 gens each).
  * MGSM (`qwen3-30b-a3b` worker, `qwen3.5-27b` designer, which used 54 calls and 75.7k tokens/q unpenalized): run `cost_lambda = 0.005` (30 gens).
  * Measure whether explicit token penalties shift the Pareto frontier (higher accuracy at matched call/token budgets vs unpenalized search and vs Debate/Self-Refine).
* **Part B — Fixed cross-evaluation (`experiments/slurm/crosseval.slurm`):**
  * Transfer the validation-selected generated designs from ARC (`Phi-4` winners), DROP (`Mistral-7B` winner), and MGSM (`Qwen3-30B-A3B` winners) across the other open workers (`Mistral-7B`, `Phi-4`, `Qwen3-30B-A3B`, `Qwen3.5-27B`) using the fixed `crosseval.slurm` (generated designs only, explicit `--valid_size`, full `WORKER_SERVE_ARGS` / `WORKER_MODEL_PATH`).
  * Collect full Layer 2 (`call_log.jsonl` with `question_idx`) to measure runtime topology entropy (`dataflow_graph.py`) and compare adaptivity across workers.
* **Estimated compute:** ~80 H100 GPU-hours.

## Budget and execution order

| Order | Experiment | H100 GPU-hours (est.) | Prerequisite / Gate |
|-------|------------|-----------------------|---------------------|
| 1 | VR0: `07_e2e_cpu.slurm` offline gate | 0 (genoa CPU) | All harness & analysis fixes committed |
| 2 | V1: Re-run `analysis.slurm` on existing archives | 0 (genoa CPU) | VR0 pass |
| 3 | V2: Stock-format controls (MGSM, ARC, DROP) | ~45 | VR0 pass (`afterok`) |
| 4 | V3: Phi-4 direct controls + ARC/DROP replicates (`b`, `c`) | ~160 | VR0 pass + `worker_free.slurm` |
| 5 | V4: Native-reasoning search panels (ARC, ARC-hard v2, MGSM) | ~150 | VR0 pass + `worker_free.slurm` |
| 6 | V5: Cost-penalized search (Q3) + fixed `crosseval.slurm` (Q5) | ~80 | V3 complete |
