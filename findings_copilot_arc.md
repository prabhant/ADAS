---
title: ADAS on ARC with GitHub Copilot models
description: Results of the pre-registered Copilot ARC study, which passed its gate and stopped at the validation screen because no worker left the required headroom
ms.date: 2026-11-03
ms.topic: reference
---

## Summary

The ARC study in [experimental_plan_copilot_arc.md](experimental_plan_copilot_arc.md)
ran on 2026-11-03 through its gate (A0) and validation screen (A1). It then stopped,
as the plan prescribes, because no worker qualified for a search.

* All three hosted workers are near the ceiling on the 20 validation tasks. Stock
  code Chain-of-Thought (CoT) scores 94.0% for Claude Haiku 5.5, 94.0% for GPT-6
  Luna and 89.0% for GPT-5.6 Luna. The pre-registered band is 10% to 85%.
* Each worker's best one-call agent reaches 92% to 98%, above the 90% ceiling for a
  one-call control. Format-explicit code CoT scores 97%, 98% and 92%.
* The hand-designed multi-call seeds leave 0 to 8 points to gain. Self-Consistency,
  Self-Refine and Quality-Diversity reach 98% to 100% for every worker.
* No search, test evaluation, or designer comparison ran. `selection_arc` stays unset,
  so the runner refuses every search cell. None of the 60 test tasks was evaluated;
  the test split is still unused.
* Spend: 811.7 AI credits ($8.12) of the 12,000-credit ARC tranche. The Copilot
  campaign has spent 13,425 of its 50,000 credits.

Practical reading: on these 5x5-grid public ARC training tasks, today's lightweight
hosted models already solve almost everything with one call. The validation-selected
fixed comparator would sit at or near 100%, so the plan's practical bar, +5 points over
that comparator, cannot be met. A search here would measure noise, not scaffolding.

## Decision record

The selection rule was fixed before the screen ran, and
`python experiments/local/arc_report.py screen --write` applied it mechanically:

1. Eligible workers have stock code-CoT accuracy (the 5-pass production baseline)
   from 10% through 85%, and their strongest one-call control is below 90%.
2. Rank eligible workers by the best multi-call seed minus the best one-call agent.
3. If none qualify, stop after the screen. Do not select by test scores, suppress
   reasoning, impose a harmful output cap, or silently change the dataset.

| Worker             | CoT baseline   | Best one-call   | Best multi-call   | Gain   | Eligible   |
|--------------------|----------------|-----------------|-------------------|--------|------------|
| claude-haiku-5.5   | 94.0%          | 97.0%           | 100.0%            | +3.0   | No         |
| gpt-6-luna         | 94.0%          | 98.0%           | 99.0%             | +1.0   | No         |
| gpt-5.6-luna       | 89.0%          | 92.0%           | 100.0%            | +8.0   | No         |

Every worker fails both conditions. Outcome: stop. `selection_arc` is left unset.
Phases A2 and A3 (8 searches, controls, attribution, effort and transfer) did not run.

## Validation screen (A1)

Twenty validation tasks, 5 passes each (100 scored runs per agent). Each cell gives
accuracy, calls per run and AI credits per run. The CoT column under "Seeds" is the
seed cell's own CoT run, measured separately from the 5-pass baseline.

| Worker             | CoT baseline   | Seeds: CoT             | Direct-Grid CoT        | Bare Direct Grid       | Format-Explicit Code CoT   |
|--------------------|----------------|------------------------|------------------------|------------------------|----------------------------|
| claude-haiku-5.5   | 94.0%          | 98.0% (1, 0.144)       | 90.0% (1, 0.128)       | 93.0% (1, 0.103)       | 97.0% (1, 0.137)           |
| gpt-6-luna         | 94.0%          | 90.0% (1, 0.069)       | 84.0% (1, 0.077)       | 87.0% (1, 0.073)       | 98.0% (1, 0.081)           |
| gpt-5.6-luna       | 89.0%          | 89.0% (1, 0.175)       | 85.0% (1, 0.144)       | 85.0% (1, 0.158)       | 92.0% (1, 0.172)           |

| Worker             | Self-Consistency    | Self-Refine         | LLM Debate          | Quality-Diversity   |
|--------------------|---------------------|---------------------|---------------------|---------------------|
| claude-haiku-5.5   | 99.0% (6, 0.831)    | 100.0% (4, 0.428)   | 99.0% (5, 0.636)    | 100.0% (4, 0.372)   |
| gpt-6-luna         | 99.0% (6, 0.434)    | 98.0% (4, 0.212)    | 98.0% (5, 0.328)    | 99.0% (4, 0.210)    |
| gpt-5.6-luna       | 100.0% (6, 0.948)   | 100.0% (4, 0.432)   | 92.0% (5, 0.603)    | 100.0% (4, 0.473)   |

Paired differences use a task-clustered bootstrap: passes are averaged within each
task, then the 20 tasks are resampled (10,000 times).

* Multi-call seeds minus format-explicit code CoT: Claude Haiku 5.5 +2 to +3 points,
  GPT-6 Luna 0 to +1, GPT-5.6 Luna +8 [+2, +16] for Self-Consistency, Self-Refine and
  Quality-Diversity. GPT-5.6 Luna is the only worker with a measurable seed gain, and
  its CoT (89%) and best one-call agent (92%) are still above the registered ceilings.
* Formatting the code field matters for GPT-6 Luna: format-explicit code CoT is +8.0
  [+1.0, +17.0] over the seed cell's stock CoT. For the other two workers the
  difference is within noise (-1 and +3 points).
* Asking for the grid directly, with or without step-by-step thinking, is never better
  than writing code. Direct-grid CoT trails code CoT by 4 to 8 points for every worker.
* Re-run noise is large on 20 tasks. The same stock CoT, measured in two cells, scored
  94% and 98% for Claude Haiku 5.5 (+4.0 [0.0, +11.0]) and 94% and 90% for GPT-6 Luna.
  Differences of a few points between agents here are not interpretable.
* Headroom is concentrated in a few tasks. Every agent solved all 5 passes of 13, 10
  and 9 of the 20 tasks (Claude Haiku 5.5, GPT-6 Luna, GPT-5.6 Luna). For each worker,
  only one task was never solved on all 5 passes by any one-call agent.
* Provenance: every scored run of every agent made at least one worker call. No answer
  came from code alone.

## How it ran

| Item                           | Value                                                                |
|--------------------------------|----------------------------------------------------------------------|
| Gate (A0)                      | 01:45 to 02:20; inventory, audits, capability matrix, 3 smoke cells  |
| Screen (A1)                    | 9 cells, 02:20 to 03:02, `run_parallel.py --group arc_screen`        |
| Account pace                   | `all=200` calls per minute (the plan's calibration start)            |
| Model calls in the screen      | 7,200 (2,400 per worker), all answered                               |
| Errors, truncation             | 0 rate-limit or call errors, 0 `finish_reason: length`               |
| Runtime-initiated calls        | 0 in production cells (see the GPT-6 Luna audit below)               |
| Worker JSON extracted          | Claude Haiku 5.5 806 of 2,400 calls; GPT-6 Luna 1; GPT-5.6 Luna 0    |

Gate findings:

* Inventory: every registered model is still offered, and prices match
  `copilot_models.yaml`.
* Overhead audit: Claude Haiku 5.5 passed. GPT-6 Luna first failed one check: a
  single request took 940 s, and its usage was labelled runtime-initiated, consistent
  with an internal retry after a stall. The probe runs without `caffeinate`. A rerun
  under `caffeinate` passed every check, and no production cell logged a
  runtime-initiated call.
* Capabilities: 100% valid JSON and working schema replies for all three models, and
  reasoning effort changes output tokens. Neither `max_tokens` nor `temperature` is
  honoured by the Copilot SDK, so all calls (including multi-sample seeds and controls)
  used provider defaults, as on DROP.
* Smoke (33.5 credits): both designers returned schema replies and continued their
  Reflexion and debug sessions, and a batch round of three proposals ran
  concurrently from one snapshot. There were no errors or truncation.
* Typical ARC worker call (median): Claude Haiku 5.5 1,325 output tokens (866
  reasoning), GPT-6 Luna 505 (322), GPT-5.6 Luna 493 (262).

## Spend

| Item                                            | Credits   |
|-------------------------------------------------|-----------|
| A0 probes (inventory, 3 audits, capabilities)   | 2.6       |
| A0 smoke (3 cells)                              | 33.5      |
| A1 screen: Claude Haiku 5.5                     | 292.4     |
| A1 screen: GPT-6 Luna                           | 156.3     |
| A1 screen: GPT-5.6 Luna                         | 326.9     |
| Total                                           | 811.7     |

The searches would have cost far more than on DROP. ARC worker calls cost 0.07 to
0.17 credits each, against about 0.016 on DROP. The projection uses the screen's
per-call costs and assumes designs of about 5 calls per run, about 20 validation
evaluations per search, and the registered lean test. On that basis, the eight-search
core alone would cost roughly 13,000 credits with GPT-6 Luna, and 26,000 to 31,000
with Claude Haiku 5.5 or GPT-5.6 Luna. Even a qualifying worker would have exceeded
the 12,000-credit tranche and needed a revised registration.

## Implementation delivered

The plan's prerequisites are implemented and covered offline. They are reusable for
any future ARC registration:

* [_arc/search.py](_arc/search.py) has the Copilot-era search loop (sequential and
  batch rounds), lean validation-ranked testing, credit fields, worker-only sandbox
  access, and seed caches keyed to the split hashes. It also adds per-run worker-call
  provenance, a worker-disabled attribution mode, a read block on dataset and results
  directories while agent code runs, and rejection of agent code that reaches
  evaluation internals.
* [_arc/arc_controls.py](_arc/arc_controls.py) holds the frozen controls: direct-grid
  CoT, bare direct grid, format-explicit code CoT, and 5-sample code and direct-grid
  plurality votes.
* [run_cell.py](experiments/local/run_cell.py) supports per-study selection blocks,
  control agents, initial-archive cells, grouped `best_of` and `selected_of` test
  archives, search-only smoke cells, and ARC batch rounds.
  [arc_report.py](experiments/local/arc_report.py) applies the screen rule and reports
  task-clustered results.
* The `cpa_*` cells, `selection_arc`, and groups `arc_gate`, `arc_screen`, `arc_search`,
  `arc_controls`, `arc_attrib` and `arc_secondary` are in
  [copilot_cells.yaml](experiments/config/copilot_cells.yaml).
  `global_max_credits` is 24,613, the reconciled 12,613 plus the 12,000 tranche.
* The merge commit `33a9443` had left conflict markers in
  `experiments/adas_ext/instrumentation.py`, `experiments/adas_ext/model_router.py`,
  `_drop/search.py`, `.gitignore` and `experiments/tests/search_e2e.py`. Every search
  domain failed to import until both sides were kept. `RUNLOG.md` still contains
  markers from that merge; it was left untouched.

Offline checks, all passing: `search_e2e.py` for ARC, DROP, MGSM and GPQA (the
native-reasoning section is skipped for GPQA, which has no such mode),
`copilot_gateway_test.py`, and `copilot_e2e.py`, which now includes ARC through the
runner and gateway.

## Options for a new registration

Each option needs its own registration and budget approval before any test result
is read. None was run:

* A harder task set: these splits keep only tasks whose first training grid is at
  most 5x5 ([data_select.py](_arc/data_select.py)). A fixed, seeded sample of larger
  ARC training or evaluation tasks would restore headroom. It needs new split files,
  hashes, and a fresh screen.
* A weaker worker with the same tasks, such as an older or smaller hosted model, if
  one is offered. The plan forbids suppressing a worker's reasoning to manufacture
  headroom.
* Scoring every test case of the 9 multi-test tasks, as a separately registered arm.
