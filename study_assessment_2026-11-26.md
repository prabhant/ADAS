---
title: ADAS study and designer-crossover assessment
description: Synthesis of changes on the designer-crossover branch and evidence-backed answers to seven core research questions across the open-model and Copilot SDK campaigns
ms.date: 2026-11-27
ms.topic: reference
---

## Conversation context and metadata

* Date: 2026-11-26
* Timestamp: 2026-11-26T17:51:00+01:00
* Repository: `prabhant/ADAS`
* Branches inspected: `main` (`555ca7e`), `copilot-experiments` (`cecd43b`), and `designer-crossover` (`c15bad1`, plus uncommitted edits and completed results in the `../ADAS-crossover` worktree)
* Scope of request: Review all changes on the `designer-crossover` branch, assess the combined study findings across open vLLM models (MMLU, MGSM, DROP, ARC, batch 15 controls) and GitHub Copilot SDK models (Phases 0 to 3, GPT-6 Luna replication, ARC screen, and DROP-hard / ARC-hard v2 crossover), and answer seven targeted questions
* Updated 2026-11-27: `designer-crossover` (`3f5035f`) is merged into `main` (`1f568a9`), the ARC-hard worker-disabled attribution has run, and [findings_copilot_crossover.md](findings_copilot_crossover.md) is complete. Statements below that this changed are corrected in place.
* Updated 2026-11-30 (post-audit reconciliation): `crossover_report.py` now pools both Format-CoT / ARC-control runs instead of comparing against Run 1 alone (dropping `Sonnet -> Luna rep a` on DROP-hard from `+4.8 [+0.6, +9.0]` to `+3.3 [-0.6, +7.2]`, n.s., and shifting `Sonnet -> Sonnet` to `+5.5 / +6.2`), and explicit caveats are added below for the DROP-hard 2x2 family/selection-bias confounds, question-only CIs (ignoring `n = 2` run variance), ignored Copilot `temperature`, and uneven `claude-sonnet-5` double-billing. See [experimental_plan_rerun_copilot.md](experimental_plan_rerun_copilot.md) and [experimental_plan_rerun_vllm.md](experimental_plan_rerun_vllm.md) for the follow-up experiments required to close each caveat.

## Summary of changes on `designer-crossover`

The `designer-crossover` branch adds 8 commits (32 files, +7,563 / -205 lines) over `main`, plus uncommitted reporting updates and completed ARC-hard v2 results in `../ADAS-crossover` (finished at 16:51 on 2026-11-26, about one hour before this assessment).

* Merged `copilot-experiments` (`cecd43b`, `18c6952`), bringing in the Copilot ARC search loop (`_arc/search.py`), ARC frozen controls (`_arc/arc_controls.py`), per-run worker-call provenance, `--worker_disabled` attribution support, sandbox read guards, `arc_report.py`, `findings_copilot_luna.md`, and `findings_copilot_arc.md`.
* Pre-registered the designer x worker crossover plan (`experimental_plan_copilot_crossover.md`) with three documented amendments: dropping Claude Sonnet 5.5 as an ARC worker on cost (~6.6 credits/call) and hangs (Amendment 1), replacing content-filtered Claude Haiku 5.5 with GPT-6 Luna as the weaker worker (Amendment 2), and sharing each worker's seed test results across searches (Amendment 3, `experiments/local/seed_share.py`).
* Built two fixed, unsaturated splits (`experiments/local/crossover_splits.py`): `DROP-hard v1` (428 questions from 7,772 unused DROP dev records failed by held-out GPT-5.6 Luna format-CoT and audited as `correct` by held-out GPT-6.1 Sol; 128 val / 300 test) and `ARC-hard v2` (101 single-test ARC-AGI-1 evaluation tasks up to 12x12, 30 val / 71 test, 2 passes, each transformed with a task-seeded colour permutation and dihedral symmetry).
* Hardened `experiments/serving/copilot_gateway.py` to retry and fail content-filtered empty/placeholder replies with HTTP 422 instead of scoring them as answers, enforce weighted account-wide pacing (`all=340`, `claude-sonnet-5.5=110`, Sonnet weight 3), and classify prompt-budget refusals as overflow rather than 50-minute transient retries.
* Added `experiments/local/crossover_report.py` and `experiments/local/crossover_status.py`. Uncommitted work in `../ADAS-crossover` fixes per-run test cost accounting in `crossover_report.py` and drafts `findings_copilot_crossover.md` (DROP-hard complete; ARC-hard v2 finished after the draft was written, so ARC-hard numbers below are taken directly from `crossover_report.py report`).

### Crossover headline numbers (complete, 16 searches)

Total active crossover spend across `cpx_*` cells is 85,490 credits (plus 7,621 credits in voided cells and 313 in probes and the DROP-hard audit, 93,424 in all; overall Copilot campaign spend is 106,961 credits).

| Split | Designer | Worker | Rep a test | Rep b test | Mean test | vs best seed (a / b) | vs pooled one-call control (a / b) |
|-------|----------|--------|------------|------------|-----------|----------------------|------------------------------------|
| DROP-hard | Sonnet 5.5 | Sonnet 5.5 | 82.1% | 82.8% | 82.5% | +13.7 / +14.4 | +5.5* / +6.2* (both CIs > 0) |
| DROP-hard | Haiku 5.5 | Sonnet 5.5 | 75.8% | 77.7% | 76.8% | +7.5 / +9.4 | -0.8 / +1.1 |
| DROP-hard | Sonnet 5.5 | GPT-6 Luna | 72.7% | 71.0% | 71.9% | +9.8 / +9.6 | +3.3 / +1.6 (neither CI > 0) |
| DROP-hard | Haiku 5.5 | GPT-6 Luna | 71.2% | 70.5% | 70.9% | +9.8 / +8.3 | +1.8 / +1.1 |
| DROP-hard | GPT-6 Luna | GPT-6 Luna | 61.8% | 65.5% | 63.7% | +0.4 / +3.6 | -7.7 / -4.0 |
| ARC-hard v2 | Sonnet 5.5 | GPT-6 Luna | 90.8% | 86.6% | 88.7% | +8.5* / +4.2 | +19.0* / +14.8* |
| ARC-hard v2 | Haiku 5.5 | GPT-6 Luna | 83.8% | 84.5% | 84.2% | +1.4 / +2.1 | +12.0* / +12.7* |
| ARC-hard v2 | GPT-6 Luna | GPT-6 Luna | 92.3% | 83.1% | 87.7% | +9.9* / +0.7 | +20.4* / +11.3* |

References on test: DROP-hard format-CoT is 68.0% / 70.9% (pooled 69.5%, Luna) and 76.2% / 77.0% (pooled 76.6%, Sonnet); ARC-hard v2 Format-Explicit Code CoT is 71.8% / 71.8% (Luna), and random recombination is 61.6% (DROP-hard) and 81.7% (ARC-hard v2). Asterisks mark 95% question/task-clustered bootstrap CIs excluding 0 (note: these CIs treat the `n = 2` search runs as fixed and omit run-to-run search variance). All six ARC-hard selections have 0 zero-worker-call runs (3.2 to 9.1 worker calls/run), and inspecting the top two designs confirms they genuinely orchestrate the worker (dihedral test-time augmentation in Luna rep a; leave-one-out cross-validation in Sonnet rep a). The formal `--worker_disabled` attribution cell (`cpx_aattrib_archard_gpt-6-luna`, run 2026-11-26 at 0 credits) confirms this: all six selections complete every task run without crashing and score 0 of 142 without the worker. One caveat applies to the best design: `Dihedral-Frame Equivariant Synthesis` poses each task in all eight rotations and reflections, and one of them undoes the dihedral half of ARC-hard v2's per-task relabelling (colours stay permuted), so part of its 92.3% may come from recall of the public task rather than from the augmentation itself. Additional crossover caveats: (1) Copilot ignores `temperature`, so all Copilot runs used provider default temperatures; (2) `claude-sonnet-5.5` calls were unevenly double-billed via a hidden `claude-sonnet-5` pre-call (+63% to +81% per affected call); and (3) replacing Haiku with GPT-6 Luna under Amendment 2 confounds the DROP-hard 2x2 worker effect with model family and OpenAI Luna-family split-selection bias (`DROP-hard v1` was filtered on sibling `gpt-5.6-luna` failures).

## Answers to the seven questions

### 1. Does looking for a specialised agent beat standard methods reliably

No. Automated agent search beats strong standard methods only in narrow conditions (unsaturated tasks with verifiable execution feedback or hard multi-step reasoning under a strong designer and worker) and does not do so reliably across runs or domains.

* On saturated or knowledge-heavy tasks, search adds nothing over strong fixed baselines: 0 of 8 open designers beat Self-Consistency on MMLU (-1.4 to +1.5 pts), 0 of 8 beat LLM Debate on MGSM (-4.8 to +0.1 pts, and enabling native reasoning lets single-call CoT match JSON Debate at 90.5% vs 90.6%), and 0 of 10 Copilot searches on stock DROP beat single-call format-CoT (94.0 to 94.8%).
* On open DROP with weak Mistral-7B, only 1 of 3 designers (`Qwen3.5-27B`) beats CoT (+6.1) and format-CoT (+5.0 [+1.5, +8.5]), while trailing or tying pooled CoT-SC (+2.7 [-0.2, +5.8]).
* On open ARC with non-reasoning Phi-4, search works clearly (+9.4 to +15.1 pts over the best pooled seed for `Qwen3.5-27B` and `Qwen3.5-35B-A3B`), though `gpt-oss-120b`'s gain (+10.4) came mostly from a deterministic DSL solving 7 of 60 tasks without the worker.
* On unsaturated DROP-hard, only `Sonnet 5.5` designing for `Sonnet 5.5` beats pooled format-CoT reliably in both replicates (+5.5 and +6.2 F1, both CIs > 0), at 5x to 10x the credit cost per question (a ratio partly affected by uneven `claude-sonnet-5` pre-call double-billing). On Luna, 0 of 4 outside-designer runs beat pooled format-CoT significantly (+1.1 to +3.3; earlier single-run comparison against Run 1's 68.0% put Sonnet rep a at +4.8, which does not survive pooling with Run 2's 70.9%).
* On unsaturated ARC-hard v2, every search beats the one-call code-CoT control (+11.3 to +20.4 pts), and the two best runs (`Luna` rep a at 92.3%, `Sonnet` rep a at 90.8%) beat the best multi-call seed by +8.5 to +9.9 pts with genuinely creative algorithms. Even there, reliability is poor: the exact same `Luna` self-design setup drops 9.2 pts in rep b (83.1%, +0.7 vs best seed), and `Haiku` stays within noise of the best seed (+1.4, +2.1).
* Across the study, replicate spreads run from 2.5 to 11.8 pts and validation selection often misses the best test design, making search high-variance and expensive relative to simple prompting or upgrading the worker.

### 2. Does choice of designer matter more or choice of worker

Choice of worker matters substantially more overall, though designer choice can be decisive when a bad designer breaks formatting/reasoning or when designing for an already strong worker.

* In the 2x2 crossover on DROP-hard (Haiku/Sonnet designers x Luna/Sonnet workers), the observed worker main effect is **+8.2 points [+5.6, +11.0]** while the designer main effect is **+3.3 points [+1.7, +5.0]** (a 2.5x edge for the worker), and the best scaffolded Luna design (72.7%) still loses to plain single-call Sonnet format-CoT (76.6% pooled). Caveat: because Amendment 2 replaced Haiku with OpenAI `GPT-6 Luna` on a split filtered by sibling `GPT-5.6 Luna`, this +8.2 worker effect confounds worker capability tier with model family and split-selection bias, and the question-only CIs omit run-to-run search variance (`n = 2`). The open-model evidence below is not subject to that split-selection confound and points in the same direction.
* Across open models, worker choice spans 79 points on native ARC CoT (11% Phi-4 to 90% Qwen3.5-27B) and 47 to 77 points on MMLU/MGSM, whereas switching between functional open designers shifts test accuracy by roughly 1 to 3 points.
* Designer choice still matters in three concrete ways: avoiding pathological designer habits (`Nemotron-3-Nano` asks for `answer` before `thinking` in 30/30 MGSM designs and collapses to 44.6%; `GPT-6 Luna` omits DROP surface-form normalization and trails Haiku/Sonnet by 7 to 15 pts on DROP), unlocking gains on a strong worker (DROP-hard interaction is **+4.7 [+1.7, +7.7]**: Sonnet vs Haiku adds +5.7 on Sonnet worker vs +1.0 on Luna worker), and controlling inference cost (6 to 35 worker calls/question across open designers).

### 3. Does size of designer matter more or size of worker

Worker capability and size matter more than designer size, and for both roles training generation (especially native reasoning training) predicts performance far better than raw parameter count.

* In the 8-designer open panel (where total and active parameter counts are uncorrelated, r = -0.01 on log scale), total designer parameters show no positive relationship with test accuracy (Spearman rho = +0.26 on MMLU, -0.31 on MGSM). The 117B to 121B models (`gpt-oss-120b`, `Nemotron-3-Super`) do not outperform 27B to 35B `Qwen3.5` models on MGSM, DROP, or ARC.
* Active designer parameters correlate loosely with design complexity (dense 14.8B/26.9B designers build more agents per design) and MGSM consistency (rho = +0.52 with share of designs above seed mean), not with top test accuracy (rho = +0.07 MMLU, -0.14 MGSM).
* For workers, reasoning training beats raw dense size (on native ARC CoT, 3.5B-active reasoning MoEs score 57 to 65% vs 14.7B non-reasoning Phi-4 at 11%), and within reasoning models larger active capacity adds another large jump (`Qwen3.5-27B` reaches 90% CoT vs 57 to 65% for 3.5B-active MoEs).
* On Copilot models (using price tier as size proxy: lightweight $0.10/$0.50 vs versatile $2/$10), upgrading the worker on DROP-hard adds +8.2 pts, while upgrading the designer adds +3.3 pts overall (+1.0 on Luna, +5.7 on Sonnet) at 50x to 70x the designer spend. On ARC-hard v2, upgrading the designer from Haiku to Sonnet adds +4.6 [+0.7, +8.8], yet lightweight Luna ties Sonnet on average (+1.1 [-2.1, +4.2]) and finds the highest-scoring design overall (92.3%).

### 4. Are designer performances correlated with public leaderboard rankings

Moderately and positively, much better than parameter counts, but imperfectly and with domain-dependent rank inversions.

* Comparing the 8 open designers against Artificial Analysis Intelligence Index (AAII v4.3.2 / v4.0) rankings (`Qwen3.5-27B` ≈ `Qwen3.5-35B-A3B` > `Nemotron-3-Super` > `gpt-oss-120b` > `gpt-oss-20b` > `Nemotron-3-Nano` ≈ `Qwen3-30B-A3B` > `Qwen3-14B`), Spearman rank correlations are positive across both full panels (though underpowered at n = 8): rho = +0.62 (MMLU selected test), +0.53 (MMLU share >= seed), +0.38 (MGSM selected test), and +0.57 (MGSM share >= seed). The leaderboard-leading `Qwen3.5` pair also wins open DROP (`Qwen3.5-27B`, 46.1%) and pure-worker open ARC (`Qwen3.5-35B-A3B`, 36.0%).
* Open-model inversions come from brittle schema habits rather than general intelligence: `Nemotron-3-Nano` collapses to 44.6% on MGSM despite ranking above `Qwen3-14B`, and `gpt-oss-120b` trails `Qwen3-30B-A3B` on MGSM because some designs request answers before reasoning.
* On Copilot models, public AAII v5 rankings order the designers `Claude Sonnet 5.5` (56) > `Claude Haiku 5.5` (43) > `GPT-6 Luna` (38). DROP and DROP-hard follow this order cleanly (`Sonnet` >= `Haiku` >> `Luna`).
* On ARC-hard v2, the lightweight pair inverts: `Sonnet 5.5` averages highest (88.7%), but `GPT-6 Luna` (87.7% mean, 92.3% peak) beats `Haiku 5.5` (84.2% mean). Notably, public sub-benchmarks show a matching split: on Artificial Analysis's agentic/automation suite (`AutomationBench-AA`), `GPT-6 Luna` scores 53 to 60% against `Haiku 5.5`'s 35%. General composite leaderboards track average designer competence, while task-specific coding and formatting habits decide individual domains.

### 5. Does the designer need to be bigger, smaller, same family, different family, or same as the worker

None of these is a universal requirement; the evidence points to a capability-matching rule rather than a family or self-design rule.

* Bigger than the worker: not needed for a weak or lightweight worker. On DROP-hard for Luna, lightweight `Haiku 5.5` ties `Sonnet 5.5` (+1.0 [-1.4, +3.3]) at ~1/60th the designer credit cost; on ARC-hard v2 for Luna, `Luna` ties `Sonnet` on average and peaks higher (92.3% vs 90.8%); on open panels, 27B to 35B designers beat 120B designers.
* Smaller than the worker: fails to improve a strong worker. On DROP-hard with `Sonnet 5.5` as worker, lightweight `Haiku 5.5` only matches format-CoT (76.8%) and falls -5.7 points [-7.9, -3.5] behind `Sonnet` designing for itself (82.5%).
* Same model (self-design): no intrinsic advantage. Self-design lost heavily on DROP and DROP-hard for Luna (-7.3 to -11.3 pts vs outside Claude designers) and tied outside designers on open MGSM (`Qwen3-30B-A3B` 89.0% vs `Qwen3.5` 89.4 to 90.2%). Self-design won on DROP-hard for `Sonnet` (because Sonnet was the only frontier-tier designer tested) and in one replicate of ARC-hard for `Luna` (92.3%, vs 83.1% in rep b).
* Same family vs different family: cross-family pairing works well and often beats same-family self-design (Claude designing for OpenAI GPT-6 Luna on DROP; `Qwen3.5` designing for `Mistral-7B` and `Phi-4`). Match or exceed the worker's capability tier with a designer suited to the task's bottleneck, regardless of model family.

### 6. Do open models and Copilot harness models provide contradicting findings anywhere

The core conclusions agree across both arms; three apparent divergences trace back to worker capability, native reasoning, and hosted-platform behavior rather than scientific contradiction.

* Broad convergence: answer-format compliance accounts for large apparent gaps in both arms (27% unparseable answers on Mistral MMLU; 2 to 9% Python-dict replies on Haiku before repair; +12 to +24 F1 format-CoT on Copilot DROP); hand-designed seeds add near zero on native-reasoning models (-0.1 mean across 72 Copilot seed runs; -0.2 for native MGSM Debate); genuine algorithmic search wins appear on unsaturated ARC (Phi-4 open ARC and Luna ARC-hard v2); replicate/re-run noise is large in both arms.
* Divergence 1 (DROP format-CoT vs search): on Copilot stock DROP, format-CoT adds +12 to +24 F1 and beats or ties every searched design; on open DROP with Mistral-7B (batch 15 control), format-CoT adds only +1.2 [-2.1, +4.4] F1 and `Qwen3.5-27B`'s design beats it by +5.0 [+1.5, +8.5]. This reflects worker capability rather than harness differences: Mistral-7B genuinely struggles with reading/arithmetic, whereas hosted models already reason well enough on stock DROP that formatting is the only bottleneck. Once Copilot models are tested on harder questions (`DROP-hard`), `Sonnet-for-Sonnet` beats format-CoT by +5.9/+6.6 F1 as well.
* Divergence 2 (worker-free code shortcuts on ARC): on open ARC with weak Phi-4 (11% CoT), `gpt-oss-120b` wrote a deterministic DSL that solved 7 of 60 test tasks without calling the worker; on Copilot ARC-hard v2 with stronger Luna (68 to 72% CoT), all 6 selected designs called the worker on 100% of test runs and relied on worker-synthesized code (with the worker disabled, all 6 score 0 of 142).
* Divergence 3 (operational failure modes): local vLLM runs suffered context-window overflows (32k to 65k) and 4k-JSON truncation artifacts (batch 11 ARC), while Copilot runs had near-100% code-generation validity but suffered provider-side harness shifts (`Claude Opus 5.5` rejecting worker prompts, `Claude Haiku 5.5` suddenly content-filtering 100% of JSON worker replies in November 2026, `Claude Sonnet 5.5` making a hidden billed `claude-sonnet-5` pre-call, and ignored `max_tokens`).

### 7. Does benchmark saturation play a role here as well

Yes. Benchmark saturation is one of the central findings of the entire study and directly explains why standard ADAS benchmarks gave misleading results on 2025 to 2026 models.

* Three of four classic ADAS domains are saturated for modern lightweight models: on Copilot, MGSM CoT sits at 91 to 93%, MMLU at 94 to 96%, GPQA Diamond at 85 to 89%, stock ARC at 92 to 98% (one-call format-explicit code CoT; 98 to 100% seeds), and stock DROP at 94 to 95% (format-CoT). Open reasoning models show the same ceiling (MGSM native CoT 90.5%, native ARC CoT up to 90% on Qwen3.5-27B, MMLU CoT 85 to 93%).
* Saturation causes two distortions: ceiling compression hides real effects (on stock DROP, upgrading to `Sonnet 5.5` or `GPT-6.1 Sol`, raising reasoning effort, or searching for 30 generations all hit the same ~95% wall), and artificial headroom masquerades as scaffolding value (4k-JSON truncation created +17 to +28 pt "scaffold gains" on open ARC that disappeared once native reasoning was enabled; string-format mismatch created +13 to +25 pt "ADAS gains" on stock DROP that a one-line prompt matched).
* Removing saturation changed the experimental outcomes immediately: on audited `DROP-hard` (69.5 to 76.6% pooled format-CoT), `Sonnet-for-Sonnet` achieved the first clear Copilot win over format-CoT (+5.5 / +6.2 F1) and exposed the +4.7 designer x worker interaction (subject to the family/selection-bias caveats above); on relabelled `ARC-hard v2` (71.8% one-call), search unlocked +11 to +20 pt gains over single-call controls and discovered genuinely effective test-time algorithms (`Dihedral-Frame Equivariant Synthesis` 92.3%, subject to the relabelling caveat above; `Leave-One-Out Validated Cross-Pollination Consensus` 90.8%).

## Open verification items

* Done 2026-11-26: the ARC-hard worker-disabled attribution cell (`cpx_aattrib_archard_gpt-6-luna`) scores 0 of 142 for all six selections.
* Done 2026-11-27: the ARC-hard and spend sections of [findings_copilot_crossover.md](findings_copilot_crossover.md) are filled in, and the study is merged into `main`.
* Still open: the remaining DROP-hard worker-free checks, blocked by the organization's content-exclusion policy on the split file. Five of the eleven DROP-hard search cells (ten searches and random recombination) were checked: 0 of 35 seeds and 0 of 75 designs score without the worker.
* Separating the dihedral augmentation's value from undoing ARC-hard v2's relabelling would need a control that withholds the inverse frame (for example, the same design restricted to the seven non-inverting frames on each task).
* Check whether batch 15's pending blind stock-format MGSM control (`pmg_qwen3.5-35b-a3b_stock`) has finished on Snellius.
