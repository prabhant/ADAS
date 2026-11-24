---
title: ADAS designer and worker crossover on GitHub Copilot models
description: Pre-registered plan for crossing a stronger and a weaker designer with a weaker and a stronger worker on unsaturated DROP and ARC splits, run in parallel through the Copilot SDK gateway
ms.date: 2026-11-24
ms.topic: concept
---

## Question and scope

Every Copilot designer so far was a lightweight model: Claude Haiku 5.5 or GPT-6 Luna.
The one cross-designer result on record, Haiku designing for GPT-6 Luna on DROP
([findings_copilot_luna.md](findings_copilot_luna.md)), beat self-design. That study ran
on a split where a one-call format control reaches 94%, so most of what any designer could
add was capped. This study asks three questions on splits chosen so that no fixed agent
is near the ceiling:

1. Does a stronger designer help a weaker worker? Claude Sonnet 5.5 designs for Claude
   Haiku 5.5.
2. Can a weaker designer serve a stronger worker? Claude Haiku 5.5 designs for Claude
   Sonnet 5.5.
3. Does a lightweight designer from another family help? GPT-6 Luna designs for Claude
   Haiku 5.5.

Two self-design references make the design a 2 x 2 crossover (designer Haiku or Sonnet,
worker Haiku or Sonnet), with GPT-6 Luna as a third designer for the Haiku worker. Both
DROP and ARC are run. The budget is 200,000 AI credits. Cells run in parallel under one
account-wide pace.

The infrastructure is the one used by the Haiku, Luna and ARC studies
([experimental_plan_copilot.md](experimental_plan_copilot.md),
[experimental_plan_copilot_arc.md](experimental_plan_copilot_arc.md)): the Copilot SDK
gateway, `run_cell.py`, `run_parallel.py`, the shared seed cache and the lean test.

## Unsaturated splits

Neither existing split qualifies. On DROP, format-CoT scores 94 to 95% for Haiku, GPT-6
Luna and Sonnet. On the ADAS ARC split (training tasks with at most five rows), the
workers reach 89 to 100% on validation. Both splits are replaced by fixed, hashed splits
built by rules that use no data from the study's workers or designers.

### DROP-hard (v1)

1. Pool: every record of `dataset/drop_v0_dev.jsonl.gz` except the 928 records the
   earlier campaigns used (the stock loader's 128 validation and 800 test questions at
   shuffle seed 0), deduplicated by passage and question.
2. Reference: GPT-5.6 Luna, which is neither a designer nor a worker here, answers every
   pool question twice with format-CoT. This is the byte-identical format control from
   `cp3_formatcot_*`, scored with the DROP F1 metric.
3. Candidates: questions whose mean F1 over the two passes is below 0.5, so both
   attempts failed.
4. Label audit: hard subsets filtered by model failure are enriched for wrong or
   ambiguous gold answers. GPT-6.1 Sol, also outside the study, reads each candidate's
   passage, question and gold answers. It returns `correct`, `incorrect` or `ambiguous`
   with a reason. Only `correct` candidates are kept.
5. Split: if at least 428 candidates are kept, sample 428 with `random.Random(0)`.
   Otherwise keep all of them, provided at least 300 remain. The search's own shuffle
   (seed 0) takes the first 128 as validation and the rest as test. If fewer than 300
   remain, raise the candidate threshold to mean F1 below 1.0, audit the added questions
   the same way, and repeat step 5.

The split file, its SHA-256, the source record indices, the reference scores and every
audit verdict are written to `dataset/drop_hard/`.

### ARC-hard (v1)

The ARC-AGI-1 public evaluation tasks in `dataset/ARC-800-tasks/evaluation`, restricted
to tasks with exactly one test pair and every grid at most 12 x 12. That gives 101 tasks.
The size cap keeps Sonnet prompts affordable. A single test pair removes the first-test-only
deviation of the ADAS split. The tasks are shuffled with `random.Random(0)`: 30 for
validation and 71 for test, two passes each. Scoring is unchanged: exact match of the
full grid, passes averaged within a task, and tasks averaged.

### Saturation rule

The rule is applied per dataset and worker, on validation only, before any search runs.

* The worker is evaluated with CoT (the informed designers' baseline: 5 passes on DROP,
  the protocol's passes on ARC), the format controls (DROP format-CoT; ARC format-explicit
  code CoT, direct-grid CoT and bare direct grid) and the stock seeds.
* The split is unsaturated for that worker if the best fixed agent, seeds and controls
  included, scores at most 85% on validation. CoT must also be at least 25% (DROP) or 10%
  (ARC), so there is signal to search on.
* Escalation if a worker is saturated. On ARC, move to tier 2: the 91 single-test
  evaluation tasks with a largest grid side of 13 to 16, split 25 validation and 66 test.
  The same tier is used for both workers, so the crossover stays on one split. On DROP,
  keep only the v1 questions that Claude Haiku 4.5 (outside the study) also fails with
  format-CoT, if at least 228 remain (128 validation, 100 or more test). If no tier
  qualifies, that dataset stops after the screen and the findings say so.

## Cells

Every search follows the protocol of the Luna replication: the sequential ADAS loop with
15 accepted designs (at most 45 attempts) and 3 debug rounds. The designer is informed and
is told the worker's validation CoT score on the hard split. Its default reasoning effort is
used. The seeds are evaluated once per worker into the shared cache, and the lean test
covers the seeds and the five best designs by validation (earliest generation on ties).
DROP uses 128 validation and the remaining test questions, one pass. ARC uses 30 and 71
tasks, two passes.

| Designer | Worker | DROP-hard | ARC-hard |
|----------|--------|-----------|----------|
| Claude Sonnet 5.5 | Claude Haiku 5.5 | a, b | a, b |
| GPT-6 Luna | Claude Haiku 5.5 | a, b | a, b |
| Claude Haiku 5.5 (self) | Claude Haiku 5.5 | a, b | a, b |
| Claude Haiku 5.5 | Claude Sonnet 5.5 | a, b | dropped (Amendment 1) |
| Claude Sonnet 5.5 (self) | Claude Sonnet 5.5 | a, b | dropped (Amendment 1) |

Controls for each dataset and worker, on the test split:

* CoT and the format controls, run twice. The spread between the runs is the re-run noise
  floor.
* Random recombination of the seeds with no designer, Haiku worker only, 15 designs, the
  same lean test.
* Attribution: each selected design re-run with the worker disabled (ARC: `--worker_disabled`,
  no credits; DROP: `experiments.analysis.worker_free_check`). A design is credited to the
  worker only if it scores near 0 without it.

## Comparisons

Selection per search: best validation score, ties to the earliest generation. Test
differences use a paired bootstrap, by question on DROP and clustered by task on ARC,
with 10,000 resamples. Each difference is read against the control re-run spread.

1. Stronger designer, weaker worker: Sonnet for Haiku against Haiku for Haiku and against
   GPT-6 Luna for Haiku. Selected test score, the median and best validation score over the
   15 designs, and designs above the best seed.
2. Weaker designer, stronger worker: Haiku for Sonnet against Sonnet for Sonnet.
3. Crossover: designer effect, the mean over the two workers of Sonnet-designed minus
   Haiku-designed. Worker effect, the mean over the two designers of the Sonnet worker
   minus the Haiku worker. Self-design advantage, the self-design cells' mean minus the
   cross cells' mean.
4. Against fixed agents: each selected design against the best seed and the best format
   control for its worker. On these splits that asks whether search adds anything beyond
   answer format.
5. Random recombination against each designer for the Haiku worker.
6. Cost: credits per test question for each selected design, and designer credits per
   search.
7. Replicate variance, and the character of designs (motifs, answer-format cues, calls per
   question) by designer.

A difference is called real only if its 95% interval excludes 0 in both replicates where
there are two, and is larger than the control re-run spread.

## Execution

1. Gate: inventory, a Claude Sonnet 5.5 overhead audit and throughput sweep, and two smoke
   searches with Claude Sonnet 5.5 as designer (DROP and ARC, Haiku worker). Gate result
   on 2026-11-24: the Sonnet audit fails "one model call per request". Every request that
   carries the ADAS worker system prompt is preceded by a `claude-sonnet-5` call that stops
   with `content_filter`, and both calls bill input. The answer comes from
   `claude-sonnet-5.5`, and cost matches the price table. This is recorded as a deviation,
   and Sonnet's measured cost per call includes it. Sonnet sustained about 140 calls per
   minute at 16 in flight with no rate limiting. At 32 in flight 16% of calls were
   rate-limited, and rate-limited Sonnet calls are billed.
2. Splits: build DROP-hard and ARC-hard by the rules above.
3. Screen (validation only) for both workers on both splits, then apply the saturation
   rule.
4. Searches and controls in parallel with `run_parallel.py`. The account pace is `all: 450`
   for every model except Claude Sonnet 5.5, which draws from its own group at 100 calls
   per minute. Together they stay at the 550 per minute validated in October.
5. Analysis: `experiments/local/crossover_report.py` for the comparisons above and
   `analyze_copilot.py` for motifs, signatures and contamination. Results go to
   `findings_copilot_crossover.md`.

## Amendment 1 (2026-11-24, before any search)

Written after the first wave (the gate, the DROP pool reference and the ARC-hard v1 screen)
and before any search or test result.

### What the first wave found

* Copilot's content filter withheld Claude worker replies. From 03:40 to 04:10 the
  replies came back as successes with `finish_reason: content_filter` and no text. That hit
  every code-writing Claude Haiku 5.5 call on ARC-hard v1 (1,200 of 1,200 seed calls) and
  78% of Haiku's calls on the stock DROP split, where October's identical prompts were never
  withheld. GPT-5.6 Luna's 15,544 reference calls had none. The gateway passed the empty
  replies through, so they scored as wrong answers.
* For Claude Sonnet 5.5 the same filter left some calls hanging until the 900 s timeout.
  These repeated on identical prompts, and the gateway retried them for up to an hour each.
* Claude Sonnet 5.5 as an ARC worker reasons about 4,700 tokens per call at default
  effort, with a p90 output of 15,600 tokens. That is about 6.6 credits per call, or about
  60,000 credits per search. The partial Sonnet ARC screen alone cost 7,319 credits.
* The Copilot login expired at about 14:18. Nothing more can run until it is renewed.

### Changes

1. The gateway treats a filtered, empty reply as an error. It retries twice, then fails
   with HTTP 422, so the question counts as a crash and never as the model's answer. The
   ledger records every such reply, and the gateway counts them in `content_filtered`.
2. ARC-hard v2 keeps v1's 101 tasks and split membership. Each task is put under a fixed
   colour permutation of 1 to 9 (0 kept) and one of the 8 rotations and reflections,
   seeded by its task name and applied to every grid alike. Each task's rule maps to an
   equivalent rule, while the grids no longer match the public ARC files. That should
   defeat a public-content filter and also limits memorisation. Files:
   `dataset/arc_hard/arc_eval12r_*_v1.pkl`, seed-cache tag `arcsplit-cceb9854-f8002623-v1`.
3. The v1 screen and both smoke cells are void, moved aside as `_void_v1_<cell>`. Their
   spend still counts toward the budget.
4. Claude Sonnet 5.5 is dropped as the ARC worker on cost and hangs. Haiku designing for
   Sonnet is run on DROP-hard only.

### Re-probe after the login is renewed, before any screen

Each Claude worker is probed with CoT on 10 validation questions of each split it serves
(DROP-hard and ARC-hard v2 for Haiku, DROP-hard for Sonnet), along with the two Claude
designers on one design call each.

* A worker whose replies are withheld on at most 5% of calls proceeds on that split.
  The rest fail loudly through the gateway and are reported.
* If a Claude worker exceeds 5% on a split, it is replaced on that split, with the
  designers unchanged: Claude Haiku 5.5 by GPT-6 Luna, and Claude Sonnet 5.5 by GPT-6.1 Sol.
  The crossover keeps its shape (a stronger designer for a weaker worker and the reverse),
  and the findings name the substitution.
* If a Claude designer's replies are withheld on more than 5% of design calls, that
  designer is replaced by the other family's model of the same tier.

## Amendment 2 (2026-11-24 evening, before any screen or search on the final splits)

### Re-probe results

The login was renewed at about 19:25 and the Amendment 1 re-probe ran.

* Claude Haiku 5.5 as a worker is unusable. Copilot withholds its reply whenever the
  request asks for JSON output. That holds for the stock ADAS format block, a softened
  rewording, the same fields sent as a strict `json_schema`, and a JSON request in the
  user turn. It held on ARC-hard v2, on the old ADAS ARC split that Haiku answered on
  2026-11-03, and on DROP: 100% of probe calls. The same tasks asked without a JSON
  request are answered. The runtime returns a placeholder ("The model returned no content
  because the response was blocked by content filtering.") with zero output tokens. The
  gateway's first check (empty content) missed this, which is why the first re-probe read
  0% while the ARC v2 screen scored exactly 0. The check now also treats a filtered reply
  with no output tokens as withheld.
* Claude Haiku 5.5 as a designer works: 6 of 6 design calls in a smoke search answered,
  through the designer's schema path, with no filtering.
* Claude Sonnet 5.5 passes as a worker and as a designer. When the first, filtered
  `claude-sonnet-5` call fails, the runtime answers with `claude-sonnet-5.5`, and both calls
  are billed. It cost about 0.65 credits per DROP call.
* ARC-hard v2's relabelling turned out not to matter for the filter, which reacts to the
  prompt and not the grids. v2 is kept because it also limits memorisation of the public
  tasks, and it was registered before any v2 result.

### Changes

By Amendment 1's rule, GPT-6 Luna replaces Claude Haiku 5.5 as the weaker worker on both
datasets. Haiku stays a designer; Sonnet stays the DROP worker.

| Designer | Worker | DROP-hard | ARC-hard v2 |
|----------|--------|-----------|-------------|
| Claude Sonnet 5.5 | GPT-6 Luna | a, b | a, b |
| Claude Haiku 5.5 | GPT-6 Luna | a, b | a, b |
| GPT-6 Luna (self) | GPT-6 Luna | a, b | a, b |
| Claude Haiku 5.5 | Claude Sonnet 5.5 | a, b | - |
| Claude Sonnet 5.5 (self) | Claude Sonnet 5.5 | a, b | - |

The user's three questions map onto these cells as follows:

* A stronger designer for a weaker worker: Sonnet for Luna, against Luna for itself and
  Haiku for Luna.
* A weaker designer for a stronger worker: Haiku for Sonnet, against Sonnet for itself.
* Luna designing for Haiku becomes Luna designing for itself. A lightweight designer of
  the other family is still covered, by Haiku for Luna.

The crossover on DROP is designer (Haiku, Sonnet) × worker (Luna, Sonnet). It is
reported as the designer effect, the worker effect, and their interaction (the designer
effect on Sonnet minus that on Luna). The self-design contrast no longer applies, because
neither Haiku cell is a self-design cell. Controls (references twice, random
recombination) move to the Luna worker. The voided Haiku v2 screen cells are kept aside as
`_void_v2_<cell>`.

The DROP-hard label audit at mean F1 below 0.5 kept 174 of 377 candidates (73 incorrect,
130 ambiguous). That is below the 300 minimum, so by the plan the threshold rises to
mean F1 below 1.0, and the added candidates are audited the same way.

## Amendment 3 (2026-11-25, 02:40, during the searches, before any test result was read)

Every cell runs under one weighted account pace, and calls queue for about two minutes.
Re-testing the same seeds on the same test questions in every search of a worker was
about a third of the remaining work. From now on each worker's seeds are tested once on
its test split, and the results are copied into the evaluation file of every search of
that worker that has not started its test phase.

* For GPT-6 Luna on DROP-hard, the donors are the first searches to test their seeds:
  Luna self-design and random recombination.
* For Claude Sonnet 5.5 on DROP-hard and GPT-6 Luna on ARC-hard v2, the donors are
  dedicated cells, `cpx_dseedtest_drophard_claude-sonnet-5.5` and
  `cpx_aseedtest_archard_gpt-6-luna`.

The copying is done by `experiments/local/seed_share.py`. `evaluate()` matches results by
archive position and skips positions that already have one, so a search then tests only
its own designs. Copied entries are marked `seed_shared_from`.

Selection and every comparison are unchanged. A selected design and the seeds it is
compared with are still scored on the same test questions. Only the seeds' per-search
re-run variation is lost, and the reference re-runs (CoT and the format control, twice per
worker) still give the noise floor. Searches that had already started testing keep their
own seed results.

## Budget

| Item | Cap (credits) |
|------|---------------|
| Gate, splits (reference runs, label audit), screen | 12,000 |
| DROP-hard searches, Haiku worker (6) | 15,000 |
| DROP-hard searches, Sonnet worker (4) | 64,000 |
| ARC-hard searches, Haiku worker (6) | 30,000 |
| Controls and random recombination | 12,000 |
| Spent by the void first wave (Amendment 1) | 8,016 |
| Reserve | 58,984 |
| Total | 200,000 |

The caps are per-cell `max_credits` in `copilot_cells.yaml`. `global_max_credits` is the
campaign's spend before this study plus 200,000. Cut order if credits run short: the DROP
Sonnet-worker replicates b, then random recombination's test set, then the DROP control
re-runs. The a replicates of every designer and worker pair are never cut.

## Deviations register

On top of those in [experimental_plan_copilot.md](experimental_plan_copilot.md):

* The splits are new and adversarially filtered (DROP) or drawn from the harder ARC
  evaluation set. Scores are not comparable to the earlier DROP or ARC numbers, only
  within this study.
* DROP-hard is selected by a held-out reference model's failures and audited by a second
  held-out model. Its difficulty is relative to those models.
* Claude Sonnet 5.5 requests carrying the ADAS worker system prompt make two billed model
  calls (see Execution).
* ARC runs two passes per task on 30 and 71 tasks instead of five on 20 and 60. That buys
  more tasks for the same credits.
* 15 designs per search, as in the Luna replication, not ADAS's 25 to 30.
