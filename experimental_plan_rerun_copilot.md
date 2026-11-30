---
title: Experimental plan for follow-up and rerun Copilot SDK experiments
description: Pre-registered follow-up plan for GitHub Copilot SDK agents addressing audit findings, experimental confounds, incomplete attributions, and post-bugfix verifications
ms.date: 2026-11-30
ms.topic: reference
---

## Purpose and scope

A full codebase and evidence audit on 2026-11-30 identified five concrete methodological gaps or bugs affecting the GitHub Copilot SDK campaign (`experiments/results_copilot/`). The harness bugs (`LLMAgentBase.query` swallowing HTTP 422 / `content_filter` errors and unpacking JSON keys in arrival order, missing `question_idx` in `call_log.jsonl`, `Ledger` global-spend blindness across parallel gateways, and single-run `Format-CoT` comparison in `crossover_report.py`) are fixed in code. This document pre-registers the **Copilot SDK experiments** needed to close the remaining empirical confounds and incomplete controls. Open-weight vLLM reruns are specified separately in [experimental_plan_rerun_vllm.md](experimental_plan_rerun_vllm.md).

## Summary of issues addressed

* **DROP-hard 2x2 confounds:** Under Amendment 2, replacing `claude-haiku-5.5` with `gpt-6-luna` paired sibling OpenAI `gpt-6-luna` against Anthropic `claude-sonnet-5.5` on `DROP-hard v1`, which was filtered on failures of OpenAI `gpt-5.6-luna`. The observed +8.2 worker effect and +4.7 interaction therefore confound worker capability tier with model family, split-selection bias, and single-frontier-designer (`Sonnet`) asymmetry.
* **Run-level uncertainty (`n = 2`):** Question-only paired bootstraps treat the two realized search replicates per cell as fixed constants and ignore the 2.5 to 11.8 pt run-to-run search variance observed across the campaign.
* **ARC-hard v2 dihedral relabeling caveat:** `Dihedral-Frame Equivariant Synthesis` (92.3%, `cpx_a_gpt-6-luna_for_gpt-6-luna_a` gen 9) queries all 8 dihedral frames, one of which undoes the geometric half of `ARC-hard v2`'s per-task relabeling.
* **Incomplete `worker_free_check` coverage:** Six of eleven `DROP-hard` cells (including both winning `Sonnet -> Sonnet` runs) and all `cpl_*` stock Luna DROP cells have not completed empty-worker auditing.
* **Ignored `temperature` and uneven `claude-sonnet-5` double-billing:** Copilot SDK ignores `temperature` (affecting multi-sample seeds and temperature-specialized designs) and billed a hidden `claude-sonnet-5` pre-call on 71,394 of 89,264 Sonnet calls (+63% to +81% cost per affected call, unevenly across cells).
* **Swallowed worker format errors:** Under the old `LLMAgentBase.query`, bare JSON scalars (`int`/`float`) and unrecovered 422 errors were silently scored as `""` (0 F1), hitting 47 calls in `cpl_seq_claude-haiku-5.5_drop_gpt-6-luna_a` and 41 calls in `cpx_d_claude-haiku-5.5_for_claude-sonnet-5.5_a` (23 in test).

## Pre-execution gate (CR0)

Run before any paid experiment cell starts:

1. **Offline test gate:** All offline tests pass under `.venv/bin/python`:
   * `experiments/tests/copilot_gateway_test.py`
   * `experiments/tests/copilot_e2e.py`
   * `experiments/tests/search_e2e.py drop` and `experiments/tests/search_e2e.py arc`
2. **Live provider audit (`copilot_probe.py`):**
   * Run `inventory`, `audit`, and `capabilities` on every candidate model (`claude-sonnet-5.5`, `claude-haiku-5.5`, `gpt-6-luna`, `gpt-6.1-sol`, `gpt-6.1-terra`, `claude-haiku-4.5`).
   * **Double-billing check:** Record the fraction of worker-prompt calls with `len(served_models) > 1` or `n_usage_events > 1` (specifically checking whether `claude-sonnet-5` still triggers on `claude-sonnet-5.5`). Log effective single-call vs double-billed cost separately; never pool them into unadjusted cost ratios.
   * **Content-filter check:** Verify `content_filter` rate is below 5% on 32 DROP and 16 ARC worker prompts before enabling any model as a worker. Because `LLMAgentBase.query` now re-raises HTTP 422 instead of scoring `0`, persistent filtering halts/fails the cell cleanly rather than silently corrupting accuracy.

## Experiment C1: ARC-hard v2 non-inverting dihedral control

* **Priority:** P0 (cheapest, directly validates one of the study's 6 headline wins).
* **Question:** How much of `Dihedral-Frame Equivariant Synthesis` (`92.3%` on `ARC-hard v2`) comes from genuine dihedral test-time augmentation versus the single frame that inverts `ARC-hard v2`'s per-task geometric relabeling?
* **Design:** Evaluate three frozen variants on the exact 71 `ARC-hard v2` test tasks (2 passes = 142 task runs, `gpt-6-luna` worker):
  1. **Full 8-frame design (replication):** Exact code of `cpx_a_gpt-6-luna_for_gpt-6-luna_a/g9/a9`.
  2. **7-frame non-inverting control:** Identical code except the single dihedral index `k_inv` that undoes `relabel_task(name, t)` for that task is withheld (passed via a deterministic task-indexed mask outside the agent prompt, so the worker still sees 7 rotated/reflected frames, none in the original public orientation).
  3. **7-frame random-drop control:** Identical code with one uniformly chosen non-inverting frame withheld per task, matching the 7-frame compute budget of Variant 2.
* **Analysis and decision rule:** Task-clustered paired bootstrap over the 71 tasks:
  * `Delta_orientation = Variant_3 (7-frame random-drop) - Variant_2 (7-frame non-inverting)`.
  * If `Delta_orientation` has 95% CI > 0 and exceeds 3 points, credit only `Variant_2` as relabeling-clean test-time augmentation. If `Variant_2` still beats pooled `Self-Refine` (`82.4%`) with 95% CI > 0, the equivariant synthesis win stands independently of orientation recall.
* **Estimated spend:** ~650 AI credits (~142 runs x 3 variants x ~1.5 cr/run).

## Experiment C2: Complete empty-worker (`worker_free_check`) audits

* **Priority:** P0 (0 credits, CPU only; closes the unverified attribution gap on `Sonnet -> Sonnet` wins).
* **Target cells:**
  * The 6 unchecked `DROP-hard` search cells: `cpx_d_claude-sonnet-5.5_for_claude-sonnet-5.5_{a,b}`, `cpx_d_claude-haiku-5.5_for_claude-sonnet-5.5_{a,b}`, `cpx_d_claude-haiku-5.5_for_gpt-6-luna_a`, and `cpx_d_claude-sonnet-5.5_for_gpt-6-luna_b`.
  * The 8 `cpl_seq_*` and `cpl_batch3_*` stock Luna DROP cells (plus `cpl_random_drop_gpt-6-luna`).
* **Protocol:** Run `python -m experiments.analysis.worker_free_check <cells> --domain drop --results_root "$PWD/experiments/results_copilot" --test_size 300 --search_args --data_filename <path>` against a local non-excluded path to `drop_hard_v1.jsonl.gz` (matching SHA-256 `134db743...`) for the `DROP-hard` cells, and stock DROP for `cpl_*`.
* **Acceptance criterion:** All seed agents score `0.0%` (`0/7`), and any generated design scoring `> 0%` is decomposed into `real_on_worker_free` vs `real_on_rest` before crediting its gain.
* **Estimated spend:** 0 AI credits.

## Experiment C3: Post-bugfix re-evaluation of affected Copilot cells

* **Priority:** P1 (verifies whether swallowed worker `ValueError` / `JSONDecodeError` or key-ordering bugs altered test scores).
* **Target cells:** Re-run `--evaluate_only` (test archive of the 5 tested designs + seeds, 300 test questions) for:
  * `cpx_d_claude-haiku-5.5_for_claude-sonnet-5.5_a` (23 `ValueError` + 59 `JSONDecodeError` + 35 wrong-field-count test errors in original run).
  * `cpl_seq_claude-haiku-5.5_drop_gpt-6-luna_a` (20 `ValueError` + 42 `JSONDecodeError` test errors in original run).
* **Protocol:** Evaluate using the fixed `_drop/search.py` (strict `output_fields` key ordering, HTTP 422 re-raise, `question_idx` logging) and compare paired test F1 against the original `*_run_archive_evaluate.json`. Also verify Layer 2 (`dataflow_graph.py`) `topology_entropy` is now non-zero and per-question.
* **Estimated spend:** ~4,500 AI credits (~4,200 Sonnet worker + ~300 Luna worker).

## Experiment C4: Unconfounded `DROP-hard v2` balanced crossover with `n = 4` replicates

* **Priority:** P1 (resolves the 3-way confound in the DROP-hard 2x2 worker/designer effect and adds run-level CIs).
* **Split construction (`DROP-hard v2`):**
  * Draw from the 7,772 unused DROP dev questions (`drop_pool_v1.jsonl.gz`).
  * Screen the full pool twice with `Format-CoT` using **two held-out reference models from opposite families**: OpenAI `gpt-5.6-luna` (already run) AND an Anthropic reference outside the crossover (`claude-haiku-4.5`, or `claude-opus-5.5` if prompt rejection is resolved).
  * Construct a **family-balanced candidate pool**: equal numbers of questions missed by the OpenAI reference only, missed by the Anthropic reference only, and missed by both (1:1:1 strata, or union stratified equally by reference error source).
  * Audit candidate gold labels with **dual-family judges** (`gpt-6.1-sol` + `claude-sonnet-5.5` or `claude-haiku-4.5`), keeping only items both judges mark `"correct"`, targeting 428 questions (128 validation / 300 test).
* **Factorial grid:**
  * **Workers (2 tiers x 2 families if budget allows, or matched within-family + cross-family):**
    * Primary within-family OpenAI contrast: `gpt-6-luna` (lightweight) vs `gpt-6.1-sol` (powerful).
    * Primary cross-family frontier designer contrast: designers `{claude-sonnet-5.5, gpt-6.1-sol, claude-haiku-5.5, gpt-6-luna}` x workers `{gpt-6-luna, gpt-6.1-sol}` (and `claude-sonnet-5.5` if double-billing is resolved or tracked separately).
  * **Replicates:** `n = 4` independent search replicates (`a, b, c, d`) per designer x worker cell, 15 generations each, lean test (seeds tested once and shared per worker via `seed_share.py`, top 5 designs tested on 300 questions).
  * **References:** Run `Format-CoT` and stock `CoT` **3 times** per worker on the 300 test questions and **always pool all reference runs** (`crossover_report.py` default) for `vs_control`.
* **Statistical protocol:**
  * Report **both** question-clustered paired bootstrap CIs (precision on the realized designs) **and** hierarchical two-stage bootstrap CIs (resampling the `n = 4` search runs *and* the 300 test questions) plus per-cell replicate means and SDs.
  * Never claim a designer main effect or interaction unless it holds under the hierarchical run+question interval or across all 4 replicates consistently.
* **Estimated spend:**
  * `DROP-hard v2` split screen + dual audit: ~2,500 credits.
  * OpenAI within-family 2x2 (`{gpt-6-luna, gpt-6.1-sol}` designers x `{gpt-6-luna, gpt-6.1-sol}` workers, 4 reps x 4 cells = 16 searches) + cross-family `{claude-sonnet-5.5, claude-haiku-5.5}` designers on both workers (4 reps x 4 cells = 16 searches): ~45,000–65,000 credits (using `gpt-6.1-sol` avoids the `claude-sonnet-5` double-billing tax; adding `claude-sonnet-5.5` as a worker adds ~60,000–80,000 credits if still double-billed).

## Experiment C5: Temperature-honoring sensitivity control (direct API or SDK update)

* **Priority:** P2 (addresses the Copilot SDK's ignored `temperature` parameter).
* **Question:** Did running all multi-sample seeds (`Self-Consistency` at `T=0.8`, `Quality-Diversity`, `Code Sample Vote (5)` at `T=0.7`) and temperature-tuned designs (e.g., `T=0.0` normalizers) at provider default temperature distort the Copilot campaign?
* **Design:** On an endpoint that honors `temperature` (either a future Copilot SDK release verified in `copilot_probe.py capabilities` to respect `temperature`, or direct OpenAI/Anthropic API on the exact same model snapshot):
  * Evaluate on `DROP-hard` (300 test questions) and `ARC-hard v2` (71 tasks x 2 passes):
    1. `Self-Consistency` (`T=0.8` vs `T=0.0` vs default)
    2. `Format-CoT` (`T=0.0` vs `T=0.5` vs default)
    3. Top selected designs (`Token-F1 MBR`, `Counterfactual Falsification`, `Dihedral-Frame Equivariant Synthesis`) with their authored temperatures honored vs forced to default.
* **Decision rule:** If `T=0.8` improves `Self-Consistency` or `Code Sample Vote` by `>= 2.0` points over provider default, re-benchmark multi-sample baselines under honored temperatures before drawing final conclusions on scaffold headroom.

## Budget and execution order

| Order | Experiment | Credits (est.) | Prerequisite / Gate |
|-------|------------|----------------|---------------------|
| 1 | C2: Remaining `worker_free_check` audits | 0 | Local non-excluded copy of `drop_hard_v1.jsonl.gz` |
| 2 | CR0: Offline tests + live `copilot_probe` audit | ~15 | Fixed harness code |
| 3 | C1: `ARC-hard v2` non-inverting dihedral control | ~650 | CR0 pass |
| 4 | C3: Post-bugfix re-evaluation (2 affected cells) | ~4,500 | CR0 pass |
| 5 | C4: Balanced `DROP-hard v2` crossover (`n = 4` reps) | ~50,000–65,000 | CR0 + C1 + C2 complete |
| 6 | C5: Temperature sensitivity control | ~2,000 | Temperature-honoring endpoint |
