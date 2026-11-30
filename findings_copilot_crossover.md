---
title: ADAS designer and worker crossover on GitHub Copilot models, findings
description: Results of the pre-registered crossover of stronger and weaker designers with weaker and stronger workers on unsaturated DROP and ARC splits, run in parallel through the Copilot SDK
ms.date: 2026-11-26
ms.topic: reference
---

## Summary

The study pre-registered in
[experimental_plan_copilot_crossover.md](experimental_plan_copilot_crossover.md) asked
whether a stronger designer helps a weaker worker, whether a weaker designer can serve a
stronger worker, and how a lightweight designer of another family compares. It ran on two
new splits built so that no fixed agent is near the ceiling: DROP-hard, 428 audited DROP
questions that a held-out model failed, and ARC-hard v2, 101 ARC evaluation tasks with
grids of at most 12 x 12, each relabelled. Every search uses the Luna replication's
protocol: 15 designs, an informed designer, and a lean test of the seeds and the five best
designs.

Copilot changed under the study. It now withholds every Claude Haiku 5.5 reply that asks
for JSON output, so Haiku could not be a worker. GPT-6 Luna replaced it as the weaker
worker (plan Amendment 2), and Claude Sonnet 5.5 is the stronger worker on DROP only. The
cells that ran are:

| Designer | Worker | DROP-hard | ARC-hard v2 |
|----------|--------|-----------|-------------|
| Claude Sonnet 5.5 | GPT-6 Luna | a, b | a, b |
| Claude Haiku 5.5 | GPT-6 Luna | a, b | a, b |
| GPT-6 Luna (self) | GPT-6 Luna | a, b | a, b |
| Claude Haiku 5.5 | Claude Sonnet 5.5 | a, b | - |
| Claude Sonnet 5.5 (self) | Claude Sonnet 5.5 | a, b | - |

DROP-hard findings:

* A stronger designer did not help the weaker worker more than a lightweight one.
  Designing for GPT-6 Luna, Claude Sonnet 5.5 and Claude Haiku 5.5 found designs 8 to 10
  points above the best seed, and their difference is +1.0 points [-1.4, +3.3]. Both beat
  GPT-6 Luna designing for itself by 7 to 8 points. Luna's own designs were no better than
  random recombination of the seeds.
* The stronger worker gained from the stronger designer. Claude Sonnet 5.5 designing for
  itself reached 82.1 and 82.8% on test, 5.5 and 6.2 points above the pooled two-run
  format-CoT control (76.6%; +5.9 and +6.6 against Run 1 alone), with both intervals
  above 0. This is the first time in the Copilot campaign that a searched design clearly
  beat that one-call control. Claude Haiku 5.5 designing for Sonnet only matched
  format-CoT (-0.8 and +1.1 against pooled format-CoT), 5.7 points [3.5, 7.9] below
  Sonnet's own designs.
* In the 2 x 2 (designer Haiku or Sonnet, worker Luna or Sonnet) the designer effect is
  +3.3 points [+1.7, +5.0], and it sits on the stronger worker. The interaction (designer
  effect on Sonnet minus that on Luna) is +4.7 [+1.7, +7.7]. Important methodological
  caveats: (a) under Amendment 2, replacing Haiku with GPT-6 Luna as the weaker worker
  confounds worker tier with model family (OpenAI vs Anthropic) and with split-selection
  bias (`DROP-hard v1` was filtered on failures of sibling OpenAI model GPT-5.6 Luna);
  (b) only one frontier designer (Sonnet, same family as the Sonnet worker) was tested in
  the 2 x 2; and (c) the bootstrap CIs resample test questions only, treating the n = 2
  search replicates per cell as fixed and excluding run-to-run search variance.
* Against the pooled two-run format control (69.5% Luna, 76.6% Sonnet), no search beat
  format-CoT on GPT-6 Luna: the outside designers' selections are +1.1 to +3.3 points
  above pooled format-CoT and all four 95% CIs include 0 (earlier single-run reporting
  against Run 1's lower 68.0% put Sonnet rep a at +4.8 [+0.6, +9.0], which does not
  survive pooling with Run 2's 70.9%). For Sonnet's own designs both intervals stay well
  above 0 (+5.5 [+2.2, +8.6] and +6.2 [+3.1, +9.3]). On the earlier, easier DROP split
  format-CoT was never beaten.
* Cost: Claude Sonnet 5.5 as a designer cost 480 to 840 credits per search, against about
  10 for Haiku or Luna. On the Sonnet worker the selected designs cost 2.7 to 5.3 credits
  per question, five to ten times Sonnet's format-CoT (0.54). Caveat: Copilot billed a
  hidden `claude-sonnet-5` pre-call alongside `claude-sonnet-5.5` on 71,394 of 89,264
  Sonnet calls (100% of format-CoT, ~53% of Sonnet rep a, ~97% of Haiku rep a), inflating
  affected calls by +63% to +81% (0.77–0.80 vs 0.44–0.47 cr/call), so reported Sonnet
  spend and cost ratios include uneven platform double-billing. The best design for Luna,
  at 0.06 credits per question, scored below Sonnet's format-CoT (72.7% against 76.6%
  pooled).

ARC-hard v2 findings:

* Here the stronger designer did help the weaker worker. Claude Sonnet 5.5's selected
  designs for GPT-6 Luna scored 90.8 and 86.6% on test, against 83.8 and 84.5% for
  Claude Haiku 5.5's: +4.6 points [+0.7, +8.8] averaged over replicates (+7.0 in
  replicate a, +2.1 in b). Haiku's selections were within noise of the best seed (+1.4
  and +2.1).
* GPT-6 Luna designing for itself tied Sonnet on average (Sonnet minus Luna +1.1
  [-2.1, +4.2]). Its replicate a selected the best design of the study, Dihedral-Frame
  Equivariant Synthesis, at 92.3% (+9.9 [+4.2, +16.2] over the best seed). Replicate b's
  selection scored 83.1% (+0.7), although the same search also tested a design at 90.1%
  that validation did not pick.
* Every search beat the one-call control (format-explicit code CoT, 71.8%) by 11.3 to
  20.4 points, with every interval above 0. Most of that gain is already in the
  multi-call seeds (Self-Refine scored 82.4%). Against the best seed only Sonnet's and
  Luna's replicate a have intervals above 0. Random recombination of the seeds reached
  81.7%.
* No selected design solves anything without the worker. With the worker disabled, all
  six scored 0 of 142 task runs.
* Cost: the selected designs cost 0.57 to 1.55 credits per task run, 3.5 to 9.5 times
  the control (0.16). Sonnet as a designer cost 715 to 789 credits per search, against
  34 to 42 for Haiku and 15 to 16 for Luna.

Answers to the three questions, across both splits:

* Stronger designer for the weaker worker (Sonnet against Haiku, both designing for
  Luna): no measurable gain on DROP-hard (+1.0 [-1.4, +3.3]) and a gain on ARC-hard v2
  (+4.6 [+0.7, +8.8]).
* Weaker designer for the stronger worker (Haiku designing for Sonnet, DROP-hard only):
  Haiku's designs only matched format-CoT and fell 5.7 points [3.5, 7.9] below
  Sonnet's designs for itself.
* GPT-6 Luna as the designer (designing for itself, because Haiku could not be a
  worker): the weakest designer on DROP-hard, 7 to 8 points below the Claude designers
  and no better than random recombination, but level with Sonnet on ARC-hard v2.

Spend: the study's ledgers record 93,424 credits, 47% of the 200,000 budget. Of these,
85,490 are in the cells reported here, 7,621 are in the voided waves (Amendments 1 and
2), and 313 are in probes and the DROP-hard audit. Claude Sonnet 5.5 as a DROP-hard
worker took 65,476 credits, 77% of the reported cells. The GPT-6 Luna cells took 3,670
credits on DROP-hard and 15,731 on ARC-hard v2.

## Splits and screen

Both splits were built by rules fixed before any data from the study's workers or
designers existed.

* DROP-hard v1: GPT-5.6 Luna (outside the study) answered all 7,772 DROP dev questions
  not used by earlier campaigns twice with format-CoT. 377 failed both times (mean F1
  below 0.5). GPT-6.1 Sol (outside the study) audited each candidate's answer key and kept
  174 (73 incorrect, 130 ambiguous). That was below the 300 minimum, so by the plan the
  threshold rose to mean F1 below 1.0: 1,124 candidates, 807 kept, and 428 sampled
  (128 validation, 300 test). SHA-256 prefix `134db743`.
* ARC-hard v2: the ARC-AGI-1 public evaluation tasks with one test pair and every grid at
  most 12 x 12 (101 tasks), split 30 validation and 71 test, two passes each. Each task is
  under a fixed colour permutation and one of the eight rotations and reflections, seeded
  by its name. The plain v1 split was voided (Amendment 1).

Validation screen, by the saturation rule (best fixed agent at most 85%, CoT at least
25% on DROP and 10% on ARC):

| Split | Worker | CoT baseline | Best fixed agent | Verdict |
|-------|--------|--------------|------------------|---------|
| DROP-hard | GPT-6 Luna | 56.9% | format-CoT, 68.8% | unsaturated |
| DROP-hard | Claude Sonnet 5.5 | 68.7% | format-CoT, 74.5% | unsaturated |
| ARC-hard v2 | GPT-6 Luna | 65.0% | Self-Refine, 83.3% | unsaturated |

On DROP-hard no seed agent beat CoT by more than 4 points on validation for either worker,
while the format instruction added 6 to 12. On ARC-hard v2 the multi-call seeds were 7 to
13 points above the best one-call control (format-explicit code CoT, 70.0%).

## DROP-hard

Reference agents on the 300 test questions, run twice:

| Worker | CoT | CoT re-run | Format-CoT | Format-CoT re-run | Credits per question (format-CoT) |
|--------|-----|------------|------------|-------------------|-----------------------------------|
| GPT-6 Luna | 60.9% | 61.8% | 68.0% | 70.9% | 0.015 |
| Claude Sonnet 5.5 | 69.1% | 69.9% | 76.2% | 77.0% | 0.544 |

The format-CoT re-run spread is 3.0 points for Luna and 0.8 for Sonnet.

Searches (selected = best validation, earliest generation on ties; differences are paired
bootstraps over the 300 questions; vs format-CoT uses the pooled mean of both reference
runs, 69.5% Luna and 76.6% Sonnet):

| Designer | Worker | Rep | Selected design (gen) | Best val | Median val | Test | vs best seed [95% CI] | vs format-CoT [95% CI] | Calls/q | Credits/q |
|----------|--------|-----|-----------------------|----------|------------|------|-----------------------|------------------------|---------|-----------|
| Sonnet | Luna | a | Evidence-Grounded Verification with Answer Calibration Reconfirmed (12) | 77.2% | 73.5% | 72.7% | +9.8 [+6.2, +13.4] | +3.3 [-0.6, +7.2] | 4.0 | 0.063 |
| Sonnet | Luna | b | Redundant Cross-Checked Calculator Verification (8) | 74.0% | 70.3% | 71.0% | +9.6 [+5.5, +13.7] | +1.6 [-1.9, +5.0] | 8.0 | 0.145 |
| Haiku | Luna | a | Target-Guided Solves with Expression Evaluation and Adjudication (15) | 75.1% | 72.2% | 71.2% | +9.8 [+5.6, +14.0] | +1.8 [-1.6, +5.2] | 8.0 | 0.150 |
| Haiku | Luna | b | Decomposed-Direct Dual Solve with Verified Operation Repair (15) | 67.4% | 62.3% | 70.5% | +8.3 [+5.1, +11.6] | +1.1 [-2.7, +4.8] | 5.0 | 0.115 |
| Luna | Luna | a | Independent-First Quote Audit (9) | 61.4% | 58.1% | 61.8% | +0.4 [-2.7, +3.3] | -7.7 [-11.6, -3.9] | 2.0 | 0.028 |
| Luna | Luna | b | Provenance-Gated Discrete Compiler (7) | 60.8% | 58.9% | 65.5% | +3.6 [-0.1, +7.1] | -4.0 [-7.8, -0.1] | 2.0 | 0.043 |
| Haiku | Sonnet | a | Strategy-Diversified Three-Strategy Vote with Enumeration (14) | 78.3% | 74.8% | 75.8% | +7.5 [+4.1, +10.8] | -0.8 [-3.7, +2.0] | 5.0 | 3.856 |
| Haiku | Sonnet | b | Adversarial Refutation Arbiter (2) | 76.0% | 72.8% | 77.7% | +9.4 [+6.1, +12.7] | +1.1 [-2.0, +4.0] | 5.0 | 4.100 |
| Sonnet | Sonnet | a | Adaptive Disagreement-Triggered Tie-Breaker Reconciliation with Answer Normalization (4) | 82.1% | 80.0% | 82.1% | +13.7 [+10.4, +17.1] | +5.5 [+2.2, +8.6] | 4.3 | 2.729 |
| Sonnet | Sonnet | b | Dual-Independent-Pipeline with Exemplar-Guided Reconciliation (9) | 83.3% | 80.2% | 82.8% | +14.4 [+11.0, +18.0] | +6.2 [+3.1, +9.3] | 6.0 | 5.262 |

Designers compared on the same worker (selected designs on test; CIs resample questions
only and treat the two realized search replicates as fixed):

| Worker | Contrast | a | b | Mean of a and b |
|--------|----------|---|---|-----------------|
| GPT-6 Luna | Sonnet minus Haiku | +1.5 [-2.3, +5.3] | +0.5 [-3.5, +4.6] | +1.0 [-1.4, +3.3] |
| GPT-6 Luna | Sonnet minus Luna | +11.0 [+7.5, +14.4] | +5.6 [+1.7, +9.4] | +8.3 [+5.4, +11.1] |
| GPT-6 Luna | Haiku minus Luna | +9.5 [+5.5, +13.5] | +5.1 [+1.4, +8.7] | +7.3 [+4.4, +10.2] |
| Claude Sonnet 5.5 | Haiku minus Sonnet | -6.2 [-9.6, -2.8] | -5.1 [-7.7, -2.5] | -5.7 [-7.9, -3.5] |

Crossover, replicates averaged:

| Effect | Estimate [95% CI] |
|--------|-------------------|
| Designer (Sonnet minus Haiku designing, mean over workers) | +3.3 [+1.7, +5.0] |
| Worker (Sonnet minus Luna working, mean over designers) | +8.2 [+5.6, +11.0] |
| Interaction (designer effect on Sonnet minus on Luna) | +4.7 [+1.7, +7.7] |

Random recombination of the seeds (no designer, Luna worker, 15 designs) found 2 designs
above the best seed on validation. Its selected design scored 61.6% on test, +0.2 against
the best seed and -7.8 [-12.0, -3.8] against pooled format-CoT. Every Sonnet- or
Haiku-designed search beat it, by 8.9 to 11.1 points; Luna's own searches by +0.2 and
+3.9.

What the designs are:

* Every Sonnet and Haiku search wrote answer-format instructions into nearly every design
  (11 to 15 of 15). Luna did so in 1 and 5 of 15, as it did on the earlier DROP split.
* The selected designs are two or three independent solves, a verification or
  adjudication step, and an answer-normalising instruction, at 4 to 8 worker calls per
  question. Luna's own selections make 2 calls.
* Worker-free check (`experiments.analysis.worker_free_check` with an empty stub worker):
  in the five DROP cells checked (both Luna self-design searches, random recombination,
  Haiku for Luna b, Sonnet for Luna a), 0 of 35 seed agents and 0 of 75 designs score
  anything without the worker. The check for the other DROP cells was blocked by the
  organization's content-exclusion policy on the split file and was not run.

## ARC-hard v2

Reference agents on the 71 test tasks (two passes each, 142 task runs), run twice:

| Agent | Run | Re-run | Credits per task run |
|-------|-----|--------|----------------------|
| CoT | 67.6% | 71.1% | 0.17 |
| Direct-grid CoT | 69.7% | 71.8% | 0.15 |
| Bare direct grid | 72.5% | 65.5% | 0.15 |
| Format-explicit code CoT (control) | 71.8% | 71.8% | 0.16 |

The one-call agents are within 7 points of each other, and re-runs differ by up to 7
points. The seeds, tested once and shared across the searches (Amendment 3), scored:
Self-Refine 82.4%, Quality-Diversity 79.6%, Self-Consistency 78.9%, LLM Debate 76.1%, and
CoT 72.5%.

Searches, all with the GPT-6 Luna worker (selected = best validation, earliest generation
on ties; differences are task-clustered paired bootstraps over the 71 tasks, averaging
each task's two passes first; vs control uses the pooled mean of both reference runs).
"Best tested" is the highest test score among the five designs each search sent to test:

| Designer | Rep | Selected design (gen) | Best val | Median val | Test | vs best seed [95% CI] | vs control [95% CI] | Calls/run | Credits/run | Best tested |
|----------|-----|-----------------------|----------|------------|------|-----------------------|---------------------|-----------|-------------|-------------|
| Sonnet | a | Leave-One-Out Validated Cross-Pollination Consensus (3) | 95.0% | 91.7% | 90.8% | +8.5 [+2.8, +14.8] | +19.0 [+12.3, +26.4] | 8.0 | 1.54 | 90.8% |
| Sonnet | b | Pattern-Hint Verification-Driven Cross-Pollinated Refinement (10) | 93.3% | 88.3% | 86.6% | +4.2 [+0.0, +9.2] | +14.8 [+8.8, +21.1] | 6.1 | 1.13 | 87.3% |
| Haiku | a | Leave-One-Out Induction with Consensus Voting (5) | 91.7% | 81.7% | 83.8% | +1.4 [-3.5, +6.3] | +12.0 [+5.6, +18.7] | 9.1 | 1.03 | 86.6% |
| Haiku | b | Max-Score Vote With Two-Step Repair (8) | 91.7% | 85.0% | 84.5% | +2.1 [-1.4, +6.3] | +12.7 [+7.4, +18.3] | 3.2 | 0.57 | 85.9% |
| Luna | a | Dihedral-Frame Equivariant Synthesis (9) | 95.0% | 86.7% | 92.3% | +9.9 [+4.2, +16.2] | +20.4 [+13.4, +28.2] | 9.0 | 1.55 | 92.3% |
| Luna | b | Differential Rule Compiler (10) | 91.7% | 85.0% | 83.1% | +0.7 [-4.9, +6.3] | +11.3 [+5.6, +17.3] | 4.3 | 0.61 | 90.1% |

Designers compared on the same worker (selected designs on test):

| Contrast | a | b | Mean of a and b |
|----------|---|---|-----------------|
| Sonnet minus Haiku | +7.0 [+2.1, +12.7] | +2.1 [-2.1, +6.3] | +4.6 [+0.7, +8.8] |
| Sonnet minus Luna | -1.4 [-5.6, +2.8] | +3.5 [-1.4, +9.2] | +1.1 [-2.1, +4.2] |
| Haiku minus Luna | -8.5 [-14.8, -3.5] | +1.4 [-3.5, +6.3] | -3.5 [-7.7, +0.4] |

The replicates disagree more than on DROP-hard. Luna's two searches are 9.2 points apart
on test, and Sonnet's are 4.2 points apart. Validation, at 30 tasks, picked the best of
the five tested designs in two of the six searches (Sonnet a and Luna a).

Random recombination of the seeds (no designer, 15 designs) found 2 designs above the best
seed on validation. Its selected design scored 81.7% on test, -1.4 against the best seed
and +9.9 against the control. Sonnet's replicate a beat it by +9.2 [+3.5, +15.5] and
Luna's replicate a by +10.6 [+3.5, +18.3]. The other four searches were within 5 points of
it, and only Sonnet's replicate b came close to significance (+4.9 [+0.0, +10.6]).

What the designs are:

* In every selected design the worker writes Python transform programs, which are run
  against the demonstration pairs. Candidates are then scored, repaired, or voted on by
  the outputs they produce.
* Leave-one-out validation over the demonstrations appeared independently in four
  searches: Sonnet a (every design from generation 3), Haiku a, and both of Luna's. The
  program is written without one demonstration, then scored on it.
* Sonnet b and Haiku b refined their designs through repeated repair, verification, and
  arbitration votes among candidate programs.
* Luna's Dihedral-Frame Equivariant Synthesis gives the worker the task in all eight
  rotated and reflected frames. It maps each frame's program back to the original frame,
  keeps the best scorer on the demonstrations, and repairs it once. A caveat: ARC-hard v2
  relabels each task with one of these eight symmetries, so one frame shows the worker
  the task in its published orientation, still under the colour permutation. This design
  may therefore partly undo the relabelling meant to limit recall of the public tasks.
  The study cannot separate that from the value of the augmentation itself.

Worker-free attribution (`cpx_aattrib_archard_gpt-6-luna`, the six selected designs rerun
on test with the worker disabled, 0 credits): every design completed all 142 task runs
without a crash and scored 0. The four Claude-designed selections returned no
transformed grid, and Luna's two returned a wrong grid. In the main runs the selections
called the worker on every task run (3.2 to 9.1 calls per run). All of the ARC-hard v2
accuracy above therefore comes from programs the worker wrote.

## How it ran

* Wall-clock: from the first call of the voided wave 1 at 23:16 on 2026-11-23 to the end
  of the last ARC-hard search at 16:51 on 2026-11-26, about 66 hours. This includes waiting for a Copilot re-login on
  2026-11-24 and the outage on 2026-11-25. The worker-free attribution ran at 21:11 on
  2026-11-26.
* All study cells ran in parallel through `experiments/local/run_parallel.py`, with up
  to 12 cells at a time. Account-wide shared pacing was set at 340 calls per minute in
  total and 110 for Claude Sonnet 5.5, with each Sonnet call counted three times against
  the total.
* Calls in the reported cells, by role and model:

  | Role | Model | Calls | Succeeded | Rate-limited | Filtered | Other errors |
  |------|-------|-------|-----------|--------------|----------|--------------|
  | Worker | GPT-6 Luna | 234,202 | 228,197 | 974 | 0 | 5,031 |
  | Worker | Claude Sonnet 5.5 | 88,502 | 84,158 | 2,650 | 47 | 1,647 |
  | Worker | GPT-5.6 Luna (DROP pool) | 16,099 | 15,544 | 555 | 0 | 0 |
  | Worker | Claude Haiku 5.5 (smoke cells) | 176 | 32 | 0 | 144 | 0 |
  | Designer | Claude Haiku 5.5 | 418 | 386 | 0 | 10 | 22 |
  | Designer | Claude Sonnet 5.5 | 312 | 282 | 5 | 0 | 25 |
  | Designer | GPT-6 Luna | 183 | 183 | 0 | 0 | 0 |

  For the GPT-6 Luna worker, 4,582 of the 5,031 other errors are the service failing to
  respond. The rest are session-start failures (260), prompt-budget overflows (140), and
  900-second timeouts (46). The gateway retries transient failures and rate limits.
  Haiku as a designer had 2.4% of its replies withheld by the filter, below the plan's 5%
  stop rule, and the gateway retried them.
* The voided waves made 2,700 Claude Haiku 5.5 worker calls, 2,329 of them withheld by
  the filter, and 4,016 Claude Sonnet 5.5 worker calls, 2,960 of them rate-limited.
* At least twice (in Haiku's and Luna's replicate a) an ARC-hard design blocked or kept
  the CPU busy until the 4-hour cap on design evaluation stopped it. The search then
  made a new attempt at that generation.
* The Claude Sonnet 5.5 searches halted on "400 The requested model is not supported"
  after the outage on 2026-11-25. They resumed from their archives.

## Deviations

* GPT-6 Luna replaces Claude Haiku 5.5 as the weaker worker (Copilot withholds Haiku's
  JSON replies), and Claude Sonnet 5.5 is a worker on DROP only (ARC cost about 6.6 credits
  per call and some calls hung). See plan Amendments 1 and 2.
* Seed test results are shared within a worker (Amendment 3). Searches that had started
  testing kept their own; the others carry entries marked `seed_shared_from`.
* Claude Sonnet 5.5 requests carrying the ADAS worker prompt frequently made two billed
  model calls (a `claude-sonnet-5` pre-call, then `claude-sonnet-5.5`) on 71,394 of
  89,264 Sonnet calls, inflating affected calls by +63% to +81% (0.77–0.80 vs 0.44–0.47
  credits/call) unevenly across cells (100% of format-CoT, ~53% of Sonnet rep a, ~97% of
  Haiku rep a). Reported Sonnet credits and cost ratios therefore include this platform
  double-billing overhead.
* Temperature is ignored by the Copilot SDK (`copilot_gateway.py` accepts, logs, and
  discards `temperature`). Multi-sample seeds (Self-Consistency, Quality-Diversity) and
  designs specifying diverse or zero temperatures all ran at each provider's fixed
  default temperature.
* On 2026-11-25 the Copilot service failed every call for about three hours, then
  answered some Sonnet requests with "400 The requested model is not supported". The
  affected cells resumed from their archives; a design evaluation in progress was rerun.
* The splits are new, and DROP-hard is filtered by a held-out model's failures (OpenAI
  `gpt-5.6-luna`). Because Amendment 2 then paired sibling OpenAI `gpt-6-luna` against
  Anthropic `claude-sonnet-5.5`, the 2 x 2 worker effect confounds capability tier with
  model family and split-selection bias. Additionally, all bootstrap intervals resample
  questions/tasks only (treating the n = 2 search replicates as fixed), and six of eleven
  DROP-hard search cells (including both Sonnet self-design runs) could not complete
  `worker_free_check` due to content-exclusion on the split file. Scores are comparable
  within this study only; see `experimental_plan_rerun_copilot.md` for follow-up controls.
