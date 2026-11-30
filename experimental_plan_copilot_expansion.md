---
title: Experimental plan for Copilot SDK expansion and missing datapoints
description: Pre-registered plan closing missing model axes, unsaturated controls, statistical power, cost-penalized search, temperature sensitivity, and third-domain coverage in the GitHub Copilot SDK arm
ms.date: 2026-11-30
ms.topic: concept
---

## Purpose and scope

This plan closes the remaining empirical gaps across the GitHub Copilot SDK arm after the audit reruns registered in [experimental_plan_rerun_copilot.md](./experimental_plan_rerun_copilot.md). It targets three areas directly:

* Missing model datapoints: non-Anthropic frontier and versatile designers, a stronger worker on `ARC-hard v2`, a three-tier within-family designer ladder for Q8, the missing cross-family lightweight-to-stronger cell, and a third vendor family.
* Missing cheap controls on unsaturated splits: compute-matched fixed voting baselines, high-to-max internal reasoning-effort sweeps (Q4), plain frontier Pareto curves (Q1 and Q2), and cross-worker transfer of winning unsaturated designs (Q5).
* Missing experimental axes and statistical rigor: the unconfounded `DROP-hard v2` crossover with `n = 4` replicates and hierarchical run-plus-question intervals (expanding C4), cost-penalized Copilot searches (Q3), a temperature-honoring sensitivity control (operationalizing C5), and a third unsaturated domain.

### Baseline state on 2026-11-30

Work already completed or running in `experiments/results_copilot/` is not repeated here:

* Experiment C2 (`worker_free_check`) is complete for all 11 `DROP-hard` cells and all 9 `cpl_*` stock Luna cells; every seed and generated design scored `0.0%` without the worker.
* Gate CR0 live probes are complete (`_probes/inventory_20261130-140530.json` and `_probes/cr0_filter_doublebill_20261130-143005.json`). Four models pass DROP and ARC worker prompts with `0%` content filtering and `0%` double-billing: `gpt-6-luna`, `gpt-6.1-terra`, `gpt-6.1-sol`, and `claude-haiku-4.5`. `claude-haiku-5.5` remains `100%` filtered as a worker, and `claude-sonnet-5.5` remains `100%` double-billed (`claude-sonnet-5` pre-call plus `claude-sonnet-5.5`, averaging `2.10` credits per call across DROP and ARC).
* Experiments C1 (`cpr_c1_arc_dihedral_gpt-6-luna`), C3 (`cpr_c3_*`), and the Anthropic half of the `DROP-hard v2` reference pool (`cpr_c4_ref_drop_pool_claude-haiku-4.5`) are already queued or running.

## Pre-execution gate (E0)

Run E0 before launching any cell that introduces an unaudited model.

1. Probe newly added candidate models from the `2026-11-30` inventory: `gemini-4-argon` (policy enabled, `$2/$10`), `mai-code-2` (policy enabled, `$1/$5`), `mai-code-2-flash` (policy enabled, `$0.10/$0.50`), and `gpt-6-astra` (policy enabled, `$10/$50`, one-call Pareto only). Run `copilot_probe.py audit`, `copilot_probe.py capabilities`, and `rerun_copilot.py cr0-filter-probe` on each.
2. Probe `claude-opus-5.5` (`$4/$20`) in **designer schema-only mode** (6 strict `json_schema` design calls, mirroring how `claude-haiku-5.5` succeeds as a designer despite worker-prompt filtering). Do not re-enable `claude-opus-5.5` as a worker unless its HTTP 400 worker rejection is gone.
3. Update `experiments/config/copilot_models.yaml` to mark `gpt-6.1-terra` as `verified: true` (audited `2026-11-30`) and register each newly passing model with exact billing rates from `models.list`.
4. Gate criteria per model: content-filter rate below `5%`, `100%` valid JSON (or strict schema for designer-only models), zero unrecovered HTTP 422 failures, and explicit logging of double-billing fraction (`len(served_models) > 1`).

Estimated E0 spend: ~80 AI credits.

## Workstream A: Cheap unsaturated controls and baselines

Run Workstream A first. Every cell is test-only (no search), takes a fraction of search cost, and immediately sharpens Q1, Q2, Q4, and Q5 before committing budget to Workstream B.

### Experiment E1: Compute-matched fixed baselines (Q1)

Headline wins on `DROP-hard` (`Sonnet -> Sonnet`, `82.1%` and `82.8%` at `4.3` to `6.0` calls per question) and `ARC-hard v2` (`90.8%` and `92.3%` at `8.0` to `9.0` calls per run) are currently compared against one-call format controls and unformatted seeds. E1 adds matched-compute fixed baselines:

* On `DROP-hard v1` (300 test questions), add a frozen control `Format-CoT Self-Consistency (5)` that runs five independent `Format-CoT` worker calls and aggregates by normalized majority vote (breaking ties by highest mean token-F1 overlap with the other four answers, matching the `Token-F1 MBR` tie-breaker). Evaluate on `claude-sonnet-5.5`, `gpt-6.1-sol`, and `gpt-6-luna` (2 passes each for noise floor).
* On `ARC-hard v2` (71 test tasks, 2 passes), run the existing frozen controls `Code Sample Vote (5)` and `Direct-Grid Sample Vote (5)` from `_arc/arc_controls.py` on `gpt-6-luna` and `gpt-6.1-sol` (2 passes each).

Decision rule: compare every searched winner against its worker's compute-matched 5-sample fixed control using paired question-clustered (DROP) or task-clustered (ARC) 10,000-resample bootstrap. Credit a design with algorithmic gain beyond simple multi-sample voting only when its 95% CI lies strictly above the matched-compute fixed control.

Estimated E1 spend: ~2,200 AI credits (~1,600 for `claude-sonnet-5.5` double-billed, ~600 across `gpt-6-luna` and `gpt-6.1-sol`).

### Experiment E2: Internal reasoning effort sweep on unsaturated splits (Q4)

Earlier effort tests ran only on saturated stock DROP (`94%` to `95%` ceiling). E2 evaluates single-call `Format-CoT` on `DROP-hard v1` (300 test questions) and single-call `Format-Explicit Code CoT` on `ARC-hard v2` (71 tasks, 2 passes) across the exact `supportedReasoningEfforts` reported by `inventory_20261130-140530.json`:

| Worker            | Split       | Agent                    | Effort levels tested                   |
|-------------------|-------------|--------------------------|----------------------------------------|
| gpt-6-luna        | DROP-hard   | Format-CoT               | none, low, medium, high, xhigh, max    |
| gpt-6.1-sol       | DROP-hard   | Format-CoT               | low, medium, high, xhigh, max          |
| claude-sonnet-5.5 | DROP-hard   | Format-CoT               | low, medium, high, xhigh, max          |
| gpt-6-luna        | ARC-hard v2 | Format-Explicit Code CoT | none, low, medium, high, xhigh, max    |
| gpt-6.1-sol       | ARC-hard v2 | Format-Explicit Code CoT | low, medium, high, xhigh, max          |

Decision rule: plot accuracy against total worker tokens per question and credits per question for each one-call effort curve alongside the multi-call searched winners. If single-call `high`, `xhigh`, or `max` effort matches or exceeds a searched winner (95% CI includes 0 or favors single-call) at lower credit cost, internal reasoning dominates external scaffolding on that worker and split.

Estimated E2 spend: ~2,800 AI credits (dominated by `claude-sonnet-5.5` high/xhigh/max runs; ~900 credits if Sonnet is capped at `high`).

### Experiment E3: Plain frontier Pareto front on unsaturated splits (Q1, Q2)

Measure one-call `CoT` plus `Format-CoT` (on `DROP-hard v1`, 2 runs each) and `Format-Explicit Code CoT` (on `ARC-hard v2`, 2 runs each) for every audited non-crossover tier and family:

| Model            | Family    | Tier        | Input / output ($/1M) | Runs per split |
|------------------|-----------|-------------|-----------------------|----------------|
| gpt-6.1-terra    | OpenAI    | versatile   | 1.00 / 5.00           | 2              |
| gpt-6.1-sol      | OpenAI    | powerful    | 2.00 / 10.00          | 2              |
| gpt-6-astra      | OpenAI    | frontier    | 10.00 / 50.00         | 1              |
| gemini-4-argon   | Google    | versatile   | 2.00 / 10.00          | 2              |
| mai-code-2-flash | Microsoft | lightweight | 0.10 / 0.50           | 2              |
| mai-code-2       | Microsoft | versatile   | 1.00 / 5.00           | 2              |
| claude-haiku-4.5 | Anthropic | versatile   | 1.00 / 5.00           | 2              |

Decision rule: assemble the accuracy versus clean credits-per-question Pareto frontier on `DROP-hard v1` and `ARC-hard v2`. Report both raw billed Sonnet cost and adjusted single-call Sonnet cost separately so platform double-billing does not distort Q2 crossover points.

Estimated E3 spend: ~1,600 AI credits (or ~900 without `gpt-6-astra`).

### Experiment E4: Cross-worker transfer of winning unsaturated designs (Q5)

Earlier transfer tests ran only on saturated stock DROP. E4 evaluates the top validated unsaturated designs (no new search) across stronger, weaker, and third-family workers:

* On `DROP-hard v1` (300 test questions), evaluate `Sonnet -> Sonnet rep a` (`82.1%`), `Sonnet -> Sonnet rep b` (`82.8%`), and `Sonnet -> Luna rep a` (`72.7%`) under `gpt-6-luna`, `gpt-6.1-terra`, `gpt-6.1-sol`, `claude-sonnet-5.5`, and `gemini-4-argon` (skipping already-measured source cells).
* On `ARC-hard v2` (71 test tasks, 2 passes), evaluate `Luna rep a` (`Dihedral-Frame Equivariant Synthesis`, `92.3%`, plus its C1 7-frame non-inverting variant if C1 finds orientation leakage exceeding 3 points), `Sonnet rep a` (`90.8%`), and `Sonnet rep b` (`86.6%`) under `gpt-6.1-terra`, `gpt-6.1-sol`, and `gemini-4-argon`.

Decision rule: test whether each transferred design beats the target worker's pooled one-call format control and E1 5-sample control (`95%` paired bootstrap CI > 0). Compare weak-to-strong transfer (`Luna -> Sol/Sonnet`) against strong-to-weak transfer (`Sonnet -> Luna/Terra`) to test Q5 directionality.

Estimated E4 spend: ~2,400 AI credits.

## Workstream B: Missing model axes and unconfounded crossovers

Workstream B closes the single-frontier-designer confound, the three-way `DROP-hard v1` confound, the missing ARC worker axis, the Q8 three-tier designer ladder, and `n = 2` replicate power.

### Experiment E5: Balanced DROP-hard v2 crossover and 3-tier ladder (C4)

#### Split construction (`DROP-hard v2`)

* Combine the completed `cpx_ref_drop_pool_gpt-5.6-luna` (OpenAI reference) and the in-flight `cpr_c4_ref_drop_pool_claude-haiku-4.5` (Anthropic reference) over all `7,772` unused DROP dev records (`drop_pool_v1.jsonl.gz`).
* Build a `1:1:1` family-balanced candidate pool: equal quotas of questions missed by `gpt-5.6-luna` only, missed by `claude-haiku-4.5` only, and missed by both (threshold `mean F1 < 0.5`, escalating uniformly to `< 1.0` if any stratum yields fewer than `200` audited items).
* Run dual-family label auditing (`rerun_copilot.py c4-audit`) with `gpt-6.1-sol` and `claude-haiku-4.5`, keeping only items marked `"correct"` by both judges. Sample `428` items (`128` validation, `300` test, `random.Random(0)`) into `dataset/drop_hard/drop_hard_v2.jsonl.gz`.
* Screen both workers (`gpt-6-luna`, `gpt-6.1-sol`, plus `claude-sonnet-5.5` if enabled in Tier B) on validation; require `25% <= CoT` and `best fixed agent <= 85%`.

#### Search matrix

Every search runs `15` accepted designs (`45` max attempts, `3` debug rounds), lean test (`test_top_k: 5` on `300` test questions), shared seed test per worker via `experiments/local/seed_share.py`, and `3` pooled reference runs per worker (`CoT`, `Format-CoT`, and `Format-CoT Self-Consistency (5)`).

| Group                     | Designers                                        | Workers                    | Replicates | Searches | Purpose                                              |
|---------------------------|--------------------------------------------------|----------------------------|------------|----------|------------------------------------------------------|
| Core OpenAI 3-tier ladder | gpt-6-luna, gpt-6.1-terra, gpt-6.1-sol           | gpt-6-luna, gpt-6.1-sol    | 4 (a..d)   | 24       | Unconfounded 2x2 plus 3-tier designer ladder (Q8)    |
| Cross-family Anthropic    | claude-haiku-5.5, claude-sonnet-5.5              | gpt-6-luna, gpt-6.1-sol    | 4 (a..d)   | 16       | Cross-family designer effect on balanced split       |
| Third vendor family       | gemini-4-argon                                   | gpt-6-luna, gpt-6.1-sol    | 2 (a, b)   | 4        | Non-OpenAI, non-Anthropic designer check             |
| Conditional Opus designer | claude-opus-5.5 (only if E0 schema probe passes) | gpt-6.1-sol                | 2 (a, b)   | 2        | Completes Anthropic 3-tier designer ladder           |
| Optional Sonnet worker    | gpt-6-luna, gpt-6.1-sol, claude-sonnet-5.5       | claude-sonnet-5.5          | 2 (a, b)   | 6        | Closes missing `Luna -> Sonnet` cell and checks rep. |
| No-designer baseline      | random recombination (15 designs)                | gpt-6-luna, gpt-6.1-sol    | 1 each     | 2        | Design-space floor on both workers (Q7)              |

#### Statistical protocol

* Report both question-clustered paired bootstrap 95% CIs (precision on realized designs) and two-stage hierarchical bootstrap 95% CIs (resampling the `n = 4` replicates with replacement, then resampling the `300` test questions) alongside per-cell replicate means and standard deviations.
* Claim a designer main effect, worker main effect, or designer-by-worker interaction only when the hierarchical 95% CI excludes `0` (or the effect is directionally consistent across all `4` replicates).
* Run `worker_free_check.py` (0 credits) on every completed cell before crediting any score.

Estimated E5 spend: ~2,500 credits for dual audit and screens; ~52,000 to ~68,000 credits for the 44 core OpenAI + Anthropic + Gemini searches (using clean, non-double-billed `gpt-6-luna` and `gpt-6.1-sol` workers); plus ~28,000 to ~38,000 credits if the optional 6 `claude-sonnet-5.5` worker searches are enabled while double-billing persists.

### Experiment E6: ARC-hard v2 stronger-worker and frontier crossover

`ARC-hard v2` currently has only one worker (`gpt-6-luna`) and one frontier designer (`claude-sonnet-5.5`). E6 adds a stronger worker axis and non-Anthropic frontier designers.

#### Screen and escalation rule

* Screen `gpt-6.1-sol` on `ARC-hard v2` validation (30 tasks, 2 passes: seeds plus one-call controls plus `Code Sample Vote (5)`).
* If `gpt-6.1-sol`'s best fixed agent scores `<= 85%`, run E6 on `ARC-hard v2` directly so results compare cleanly with existing `gpt-6-luna` cells.
* If `gpt-6.1-sol` saturates (`> 85%`) on `ARC-hard v2`, apply the pre-registered escalation from [experimental_plan_copilot_crossover.md](./experimental_plan_copilot_crossover.md): build **ARC-hard Tier 2** (the `91` single-test ARC-AGI-1 evaluation tasks with max grid side `13` to `16`, task-seeded colour permutation and dihedral relabelling, `25` validation / `66` test, 2 passes) and screen both `gpt-6-luna` and `gpt-6.1-sol` (or `gpt-6.1-terra` as fallback) on Tier 2 so both workers share one unsaturated split.

#### Search matrix

15 accepted designs per search, `test_top_k: 5`, shared seed tests per worker via `seed_share.py`, 2 reference re-runs (`Format-Explicit Code CoT`, `Code Sample Vote (5)`) per worker, and mandatory `--worker_disabled` attribution on every selected design.

| Designer          | Worker      | Replicates             | New searches | Purpose                                          |
|-------------------|-------------|------------------------|--------------|--------------------------------------------------|
| gpt-6.1-sol       | gpt-6-luna  | 4 (a..d)               | 4            | Non-Anthropic frontier designer on ARC           |
| gpt-6.1-terra     | gpt-6-luna  | 2 (a, b)               | 2            | Completes OpenAI 3-tier ladder on ARC            |
| gemini-4-argon    | gpt-6-luna  | 2 (a, b)               | 2            | Third vendor family on ARC                       |
| gpt-6-luna        | gpt-6-luna  | +2 (c, d; a, b exist)  | 2            | Brings self-design to `n = 4` (fixes 9.2 pt gap) |
| claude-sonnet-5.5 | gpt-6-luna  | +2 (c, d; a, b exist)  | 2            | Brings Sonnet designer to `n = 4`                |
| claude-haiku-5.5  | gpt-6-luna  | +2 (c, d; a, b exist)  | 2            | Brings Haiku designer to `n = 4`                 |
| gpt-6-luna        | gpt-6.1-sol | 3 (a..c)               | 3            | Weaker designer for stronger ARC worker          |
| gpt-6.1-sol       | gpt-6.1-sol | 3 (a..c)               | 3            | Frontier self-design on stronger ARC worker      |
| claude-sonnet-5.5 | gpt-6.1-sol | 3 (a..c)               | 3            | Cross-family frontier designer on strong worker  |
| claude-haiku-5.5  | gpt-6.1-sol | 3 (a..c)               | 3            | Cross-family lightweight designer on strong wkr  |
| random recomb.    | gpt-6.1-sol | 1                      | 1            | No-designer floor on stronger ARC worker         |

If C1 finds that inverting `ARC-hard v2`'s dihedral relabelling inflates scores by more than `3` points, automatically run the C1 7-frame non-inverting control on every new E6 winner that applies geometric transforms.

Estimated E6 spend: ~34,000 to ~48,000 AI credits (~14,000 for `gpt-6-luna` worker extensions and ~20,000 to ~34,000 for `gpt-6.1-sol` worker cells at ~`0.46 cr/call`).

## Workstream C: Missing experimental axes

### Experiment E7: Cost-penalized Copilot searches (Q3)

No Copilot search has run with `cost_lambda > 0`, leaving Q3 ("Does the search know when to stop?") answered only on open vLLM models.

#### Implementation prerequisite

In `_drop/search.py` and `_arc/search.py`, `--cost_lambda` already computes `cost_penalized_fitness = raw_median_accuracy - cost_lambda * (tokens_per_question / 1000.0)` and appends it to the archive string shown to the designer, but `_selected_for_test` still ranks generated designs strictly by `raw_median_accuracy`. Before running E7, add `--select_by_cost_penalized` (default `false` so all existing cells are unchanged) or set `test_top_k: 0` on E7 cells so the design maximizing `cost_penalized_fitness` is always tested and selected.

#### Cells

Two replicates (`a, b`) per non-zero `cost_lambda`, `15` generations, comparing against `cost_lambda = 0.0` from Workstream B and stock DROP:

| Regime      | Split       | Designer         | Worker      | `cost_lambda` values | Hypothesis tested                                              |
|-------------|-------------|------------------|-------------|----------------------|----------------------------------------------------------------|
| Saturated   | Stock DROP  | claude-haiku-5.5 | gpt-6-luna  | 0.005, 0.02          | Does penalty collapse 5 to 7 calls down to 1 to 2 calls?       |
| Unsaturated | DROP-hard v2| gpt-6.1-sol      | gpt-6.1-sol | 0.005, 0.01, 0.02    | Can search preserve accuracy gains at half the token budget?   |
| Unsaturated | ARC-hard v2 | gpt-6.1-sol      | gpt-6-luna  | 0.002, 0.005         | Does penalty prune 8 to 9 call designs without losing >3 pts?  |

Decision rule: measure median calls per question, tokens per question, credits per question, and test accuracy across `cost_lambda`. Report both raw-selected and cost-penalized-selected winners.

Estimated E7 spend: ~5,500 to ~8,500 AI credits (cost-penalized designs issue fewer worker calls than unpenalized runs).

### Experiment E8: Temperature-honoring sensitivity control (C5 operationalized)

Copilot SDK ignores `temperature` on every call, so all multi-sample seeds (`Self-Consistency` at `T=0.8`, `Quality-Diversity`, `Code Sample Vote (5)` at `T=0.7`) and temperature-tuned designs ran at each provider's default temperature.

* Endpoint: either a newer Copilot SDK version verified by `copilot_probe.py capabilities` to honor `temperature`, or direct OpenAI API calls against the matching model snapshot (`gpt-6-luna` / `gpt-6.1-sol`).
* Matrix on `DROP-hard v1` (300 test questions) and `ARC-hard v2` (71 tasks, 2 passes):
  1. `Format-CoT` at `T = 0.0`, `T = 0.5`, and provider default.
  2. `Self-Consistency` and `Format-CoT Self-Consistency (5)` at `T = 0.0`, `T = 0.7`, `T = 0.8`, and provider default.
  3. `Code Sample Vote (5)` on `ARC-hard v2` at `T = 0.0`, `T = 0.7`, and provider default.
  4. Top three discovered designs (`Token-F1 MBR`, `Counterfactual Falsification`, `Dihedral-Frame Equivariant Synthesis`) with authored temperatures honored versus forced to default.

Decision rule: if honoring `T = 0.7` to `0.8` lifts any fixed multi-sample baseline by `>= 2.0` points (`95%` paired bootstrap CI > 0) over default temperature, report temperature-adjusted baseline intervals alongside all Copilot multi-sample comparisons.

Estimated E8 spend: ~2,000 AI credits (or equivalent direct API spend, ~$20).

### Experiment E9: Third unsaturated domain screen and mini-crossover

All positive Copilot search conclusions currently rest on two domains (`DROP-hard` and `ARC-hard v2`). E9 tests whether those conclusions hold on a third verifiable task family (algorithmic math or code generation).

#### Stage 1: Screen (fixed saturation gate)

1. Candidate 1 (local dataset already in `dataset/gsmhardv2.jsonl`, `1,319` problems): sample `128` validation and `300` test items (`random.Random(0)`), and screen `gpt-6-luna` and `gpt-6.1-sol` with `CoT`, `Format-CoT`, `Python-Tool/Code CoT`, and stock seeds.
2. Candidate 2 (escalation if `GSM-Hard` saturates `> 85%` on single-call `Code CoT`): build a fixed, hashed hard math or coding split (e.g., `150` problems from AIME 2024 to 2026 or LiveCodeBench Hard, split `45` validation / `105` test) before running any search.
3. Gate: proceed to Stage 2 only if at least one worker satisfies `15% <= CoT` and `best fixed agent <= 85%` on validation. If both candidates saturate, stop at the screen and report saturation as a finding (mirroring the stock ARC decision record in [findings_copilot_arc.md](./findings_copilot_arc.md)).

#### Stage 2: Compact crossover (conditional on Stage 1 pass)

* Workers: `gpt-6-luna` and `gpt-6.1-sol` (if both pass the screen).
* Designers: `gpt-6-luna`, `gpt-6.1-sol`, and `claude-sonnet-5.5` (`n = 2` replicates, `15` generations, shared seeds, lean test), plus random recombination and `--worker_disabled` attribution.

Estimated E9 spend: ~1,200 AI credits for Stage 1 screen; ~12,000 to ~18,000 credits for Stage 2 if the screen passes.

## Companion zero-credit analyses and instrumentation

Complete these local CPU tasks alongside Workstreams A through C (0 AI credits):

* Run `experiments/local/analyze_copilot.py` on all existing crossover cells and every new E5, E6, E7, and E9 search cell so designer signatures, motifs, contamination rates, and Layer 2 `dataflow_graph` metrics cover the full Copilot campaign.
* Finish `worker_free_check.py` on the `7` remaining earlier DROP cells (`cp2_claude-haiku-5.5_drop_claude-haiku-5.5_{a,b}`, `cp3_random_drop_claude-haiku-5.5`, `cp3_effort_drop_*`, `cpl_effort_*`).
* Log per-question test prediction text (truncated to 512 chars) alongside per-question scores in `_drop/search.py` and `_arc/search.py` for all new cells to enable direct error taxonomies.
* Extend reporting (`crossover_report.py` and `rerun_copilot.py`) to report single-call equivalent cost separately from platform double-billed Sonnet cost in every Q2 table and figure.

## Execution order, decision gates, and budget

Run the phases in strict order so cheap controls gate expensive searches:

| Phase | Experiments                                             | Est. credits      | Go / no-go gate                                               |
|-------|---------------------------------------------------------|-------------------|---------------------------------------------------------------|
| 0     | E0: Probes for Gemini, MAI-Code, Astra, Opus designer   | ~80               | Pass `< 5%` filter rate and audit before enabling each model  |
| 1     | E1 + E2 + E3 + E4: Workstream A cheap controls          | ~9,000            | Completes Q1/Q2/Q4/Q5 on unsaturated splits before new search |
| 2     | Zero-credit analyses (`analyze_copilot.py`, 7 WF runs)  | 0                 | Clean baseline tables and attribution across prior cells      |
| 3     | E5: `DROP-hard v2` balanced crossover (`n = 4`, core)   | ~55,000 to 70,000 | `cpr_c4_ref_drop_pool_claude-haiku-4.5` + dual audit pass     |
| 4     | E6: `ARC-hard v2` (or Tier 2) stronger-worker crossover | ~34,000 to 48,000 | `gpt-6.1-sol` validation screen confirms `< 85%` headroom     |
| 5     | E7 + E8: Cost-penalized Q3 + temperature check (C5)     | ~7,500 to 10,500  | `--select_by_cost_penalized` tested; temp endpoint verified   |
| 6     | E9: Third unsaturated domain screen + mini-crossover    | ~1,200 to 19,200  | Stage 1 screen confirms `< 85%` headroom before Stage 2       |
| Opt.  | E5 optional `claude-sonnet-5.5` worker cells (6 runs)   | ~28,000 to 38,000 | Run only if budget allows double-billing or billing is fixed  |

### Budget cut order

If credits tighten, cut from the bottom up while protecting the highest-leverage claims:

1. Drop the optional `claude-sonnet-5.5` worker searches in E5 (the double-billed cells) and `gpt-6-astra` from E3.
2. Cap E9 at its Stage 1 screen (`~1,200` credits).
3. Reduce E6 `gpt-6.1-sol` worker replicates from `3` to `2` and drop `gpt-6.1-terra` from E6 (keeping the 3-tier ladder intact on E5 `DROP-hard v2`).
4. Never cut Workstream A (E1 through E4), the core E5 within-family plus cross-family `n = 4` grid on `gpt-6-luna` and `gpt-6.1-sol`, or E7 (`cost_lambda`).
