---
title: ADAS on ARC with GitHub Copilot models
description: Local ARC experiment plan using the DROP Copilot designers, workers, gateway, shared pacing, and replication controls
ms.date: 2026-11-03
ms.topic: concept
---

## Scope and status

Run ARC's grid-transformation tasks on this Mac through the existing Copilot SDK
gateway, with Claude Haiku 5.5 and GPT-6 Luna as designers and the same three worker
candidates used for DROP. This is ARC in `_arc/`, not AI2's multiple-choice ARC.
No GPU, SLURM allocation, or locally served model is required.

Status (2026-11-03): the prerequisites below are implemented and pass offline. The
A0 gate passed, and the A1 validation screen ran for all three workers. No worker
qualified: stock code CoT scored 89% to 94% and the best one-call agents 92% to 98%.
By the stop rule, no search ran and the test split was not evaluated.
`selection_arc` stays unset. Spend was 811.7 credits. Results are in
[findings_copilot_arc.md](findings_copilot_arc.md). Existing DROP results, its
`selection`, and its cells are unchanged.

The templates are the
[DROP plan and Luna replication](experimental_plan_copilot.md),
[Haiku findings](findings_copilot.md), and
[Luna findings](findings_copilot_luna.md). The research questions remain those in
[questions.md](questions.md); the broader design rationale is in
[followinstructions.md](followinstructions.md).

## Why ARC is the next experiment

DROP's searched gains largely disappeared against a one-call answer-format
control. ARC tests whether search helps when the worker must infer a transformation,
write or apply a program, and use example feedback.

The existing vLLM ARC panel in [findings.md](findings.md) provides two warnings:

* With Phi-4, validation-selected designs reached 30-36% test accuracy against
  roughly 17-21% for the seeds. This establishes headroom for a weak worker, not
  evidence that these stronger hosted workers will have it.
* A designer-written deterministic program solver answered 7 of 60 tasks without
  the worker. Asking for the grid directly was also competitive with code-writing
  seeds. Neither effect should be called improved worker scaffolding.

The main comparison is therefore a selected design against both the best fixed
ARC agent selected on validation and a direct-grid control, not only against
Self-Consistency.

## Fixed dataset and scoring

Reuse the committed ADAS splits, not a fresh sample:

| Split      | File                                                               | Tasks | Passes | Scored outcomes |
|------------|--------------------------------------------------------------------|-------|--------|-----------------|
| Validation | [sampled_arc_val_data.pkl](dataset/sampled_arc_val_data.pkl)         | 20    | 5      | 100             |
| Test       | [sampled_arc_test_data.pkl](dataset/sampled_arc_test_data.pkl)       | 60    | 5      | 300             |

Read-only inspection on 2026-11-02 found no duplicate full-task records within
either split and no identical full-task record shared between them. The file
SHA-256 digests are:

```text
validation 2c54a6a28ebf899b3bd967aff9349524986d2ee934a8507423ba18c15f591c42
test       1755f7717f0a195ed1c7f60da80ddb7110f5baacc30e5fdcb4bd2f8104ab81b3
```

Before spending, also check overlap by canonical training pairs plus scored test
input, excluding labels. Save an ordered content-hash manifest for task identity.
Do not rerun [data_select.py](_arc/data_select.py): it samples without a fixed seed
and writes new pickle files.

Preserve [search.py](_arc/search.py)'s current protocol:

* Score exact equality of the complete predicted grid against `test[0].output`.
  No partial cell credit and no pass-at-5 headline.
* Average the five independent pass outcomes per task, then average tasks.
  Five passes do not turn 60 test tasks into 300 independent tasks.
* Keep fixed split order. `shuffle_seed` does not resample ARC or seed the hosted
  service; search replicates measure service and search nondeterminism.
* Expose training examples and test input, never test output, to generated agents.
  Feedback helpers may use training examples only.

One validation task and eight test tasks contain multiple test cases. The current
formatter prints all test inputs, but execution and scoring use the first one.
Keep this behavior for comparability and record it as a deviation from an
all-test-cases ARC benchmark. Changing it requires a separately registered arm.
These public training tasks are not a private ARC-AGI evaluation.

## Models and selection before search

Use the existing model IDs in
[copilot_models.yaml](experiments/config/copilot_models.yaml):

* Designers: `claude-haiku-5.5`, `gpt-6-luna`, at default reasoning effort
* Worker candidates: `claude-haiku-5.5`, `gpt-6-luna`, `gpt-5.6-luna`
* Transfer targets: the two candidates not selected as the primary worker

Do not assume the DROP worker ranking transfers to ARC. Screen all three on
validation only, with five passes and identical prompts:

1. The five stock ARC seeds: Chain-of-Thought, Self-Consistency with
   Chain-of-Thought, Self-Refine (Reflexion), LLM Debate, and Quality-Diversity.
2. Direct-grid CoT: one worker call with `thinking` and `answer`, requesting only
   a serialized rectangular integer grid in `answer`, without generating code.
3. Bare direct grid: the existing ARC bare baseline, without explicit CoT.
4. Format-explicit code CoT: the stock one-call code CoT plus a fixed instruction
   to return only executable `transform(grid)` code in the code field, without
   fences or tests. Keep all other wording unchanged.

The fourth control checks formatting and extraction rather than new reasoning.
The stock ARC system prompt already specifies output shape, so its effect may
be small. Freeze these prompts before the screen; do not copy instructions from
later winning designs.

Select the primary worker by this rule:

1. Eligible workers have stock code-CoT accuracy from 10% through 85%, inclusive,
   and their strongest one-call control is below 90%.
2. Rank eligible workers by the largest gain of a multi-call seed over the
   strongest one-call control.
3. Break ties by lower measured seed-evaluation credits, then in this fixed order:
   Claude Haiku 5.5, GPT-6 Luna, GPT-5.6 Luna.
4. If none qualify, stop after the screen. Do not select by test scores, suppress
   reasoning, impose a harmful output cap, or silently change the dataset.

The lower bound differs from DROP's 30% because the earlier ARC panel showed
useful search headroom near 10% CoT. Selection does not require a seed gain:
search can still find something the seeds miss. Report all screened workers.

## Implementation prerequisites

These were written before implementation. All were implemented on 2026-11-03; the
findings list what was delivered.

### Wire ARC into the local Copilot path

* Add an ARC domain block and isolated `cpa_*` stages/groups to
  [copilot_cells.yaml](experiments/config/copilot_cells.yaml). Use 20 validation,
  60 test, and `n_repreat: 5` explicitly; never inherit DROP's 128/300 sizes.
  Keep the existing DROP `selection` intact. Resolve ARC's selected-worker fields
  separately or materialize them only into the new ARC cells.
* [run_cell.py](experiments/local/run_cell.py) always passes `--test_top_k`,
  but ARC's parser does not accept it. Port validation-ranked lean test selection:
  five seeds plus the best five generated designs, earliest generation on ties.
  Preserve archive identity, test resume, completion accounting, and selected
  design mapping when an archive is filtered.
* Batch proposals currently work only for DROP, and the runner explicitly rejects
  them for ARC. Port the snapshot, concurrent proposal/evaluation, ordering,
  continuation, and resume semantics before enabling ARC batch cells.
* Forward explicit ARC data paths and a search-only smoke setting through the
  runner. Smoke cells must not enter production test evaluation; merely setting
  `test_size: 0` is not a substitute for skipping that phase.
* Give ARC its own validation-only screen report. The current
  [screen_report.py](experiments/local/screen_report.py) enumerates four other
  domains and applies DROP's selection rule.
* Respect the runner's CoT-baseline lookup. Produce
  `cp1_baseline_cot_arc_<worker>` and, if effort arms run,
  `cp3_effort_baseline_arc_<worker>_<effort>`, or explicitly extend the lookup
  with tested source references. Searches must not inherit DROP's baseline.
* Key seed caches by worker, effort, split identity, passes, and prompt/protocol
  identity. ARC's current key lacks dataset-content hashes; do not reuse vLLM
  caches or caches from changed controls. Use the same frozen stock-seed cache
  for comparable searches.

### Verify the measurement path

* The existing [search_e2e.py](experiments/tests/search_e2e.py) contains literal
  merge-conflict markers around GPQA/ARC support and currently fails parsing.
  Resolving this pre-existing blocker while preserving both domains is required
  before claiming offline ARC coverage.
* Extend [copilot_e2e.py](experiments/tests/copilot_e2e.py) to exercise ARC through
  runner, gateway, and real search with a scripted provider.
* Test known grids, wrong dimensions, malformed outputs, missing functions,
  transform errors/timeouts, feedback isolation, and exact outcome-vector order.
  Distinguish invalid grids from valid but wrong grids.
* Test seeds-only, strict missing-cache rejection, batch snapshots, lean test
  membership, equal generation budgets, halt/resume, SIGINT/SIGTERM cleanup,
  authentication holds, and budget accounting on the actual local platform.
* Keep scoring labels outside generated code's accessible evaluation state and
  prevent dataset-file reads from recovering them. The current generic sandbox
  restricts writes but is not a test-label read-isolation guarantee. Verify this
  boundary with a deliberate label-read attempt before searches.
* Add task-level worker-call counts and output provenance to every evaluation.
  Detect branches that answer without a worker call. Current aggregate resources
  alone cannot identify designer-only solutions.
* Build ARC reporting with task-clustered uncertainty. Do not reuse the DROP
  replication report's flat outcome bootstrap or its fixed cell IDs unchanged.

Exit gate: all focused offline checks pass, dry-run commands parse in ARC,
no test label reaches an agent, and existing DROP behavior is preserved.

## Execution phases

### A0: local and provider gate

Use the existing `.venv` and Copilot login. Refresh model inventory and capability
records before relying on October's pricing or availability:

```bash
.venv/bin/python experiments/serving/copilot_probe.py inventory
.venv/bin/python experiments/serving/copilot_probe.py audit --model claude-haiku-5.5
.venv/bin/python experiments/serving/copilot_probe.py audit --model gpt-6-luna
.venv/bin/python experiments/serving/copilot_probe.py capabilities \
    --models claude-haiku-5.5,gpt-6-luna,gpt-5.6-luna --honor_max_tokens
```

These probes are paid; run only after the offline gate and budget approval.
Then run a two-generation ARC smoke cell per designer and a batch-of-three smoke
cell. Smoke uses validation tasks only, never production test tasks.

Check schema replies, continued designer Reflexion/debug turns, worker JSON/code
extraction, reasoning-token usage, truncation, ledger reconciliation, and sandbox
operation. Do not enable `--honor_max_tokens` unless newly verified. A nominal
4,096-token setting must not accidentally reproduce the truncated ARC screens
documented in [findings.md](findings.md).

### A1: validation screen and budget calibration

Run the controls above for all three workers. Record mean accuracy, per-task
outcomes, answer/error kinds, calls, tokens, reasoning tokens, latency, credits,
and truncation frequency. Inspect every truncated or extraction-failed case.
If the measurement path is clipping valid answers, fix it before selection and
rerun affected validation cells under a newly frozen protocol.

Apply the fixed worker rule and write the decision and baseline references before
any search. Select the strongest fixed comparator on validation across all stock
seeds and controls; break ties by lower credits, then a frozen agent-name order.
Estimate production spend from ARC call lengths, not DROP's credits per question.

### A2: replicated designer search

Use the selected worker at default effort for every cell:

| Axis       | Values                               |
|------------|--------------------------------------|
| Designer   | Claude Haiku 5.5, GPT-6 Luna           |
| Search     | Sequential, batch of 3                |
| Replicate  | a, b                                 |
| Budget     | 15 accepted designs, 45 attempts      |
| Validation | 20 tasks x 5 passes per design        |
| Test       | Five seeds plus top 5 designs, 60 x 5 |

This makes eight searches, matching the Luna replication's design budget.
Batch search has five rounds; every proposal in a round sees the same archive
snapshot, with results exposed only in the next round. Sequential search exposes
each result before the next proposal. Keep debug and reflection limits equal.
Attempts and failures are reported even when fewer than 15 designs are accepted.

Fifteen generations and lean testing are explicit deviations from the vLLM ARC
panel's 25 generations and testing every design. Do not compare their maxima as
if search budgets were matched.

Select one design per search by validation mean, earliest generation on ties.
Freeze selection before inspecting test results. Test the direct-grid and
format-explicit controls in separate test-only cells on the identical 60 tasks;
repeat those cells once to establish a service-noise reference.

### A3: attribution, effort, and transfer

Mandatory attribution for each selected design:

* Compare with code CoT, Self-Consistency, direct-grid CoT, format-explicit code
  CoT, and the fixed comparator chosen on validation.
* Report correct answers produced with zero worker calls separately. Audit
  deterministic transformations, hard-coded task patterns, and example-fitting
  program search. Treat these as designer contributions, not scaffold gains.
* Re-evaluate the selected code with a worker-call-disabled backend and explicit
  logs. Report this as an intervention, not an additive causal decomposition:
  removing calls can change control flow.
* Include fixed, validation-frozen compute controls: five independent code
  samples and five independent direct-grid samples, each using whole-grid
  plurality with earliest-sample tie-breaking. Use no test-label selection.
  Compare their observed calls and credits with the discovered designs.

Subject to the budget gate, run these secondary cells:

* One 15-design random-recombination search with the same worker, seeds, and
  validation/test protocol, to ask whether a designer beats seed remixing
* Low/high worker effort for code CoT, direct-grid CoT, the fixed comparator, and
  each designer's validation-best sequential design; keep designer effort fixed
* Transfer those two designs, selected across sequential replicates by validation
  only, to the other two workers; evaluate target-worker controls alongside them

Fresh low/high-effort searches, larger designer tiers, a 25-generation replication,
and a second primary-worker panel are deferred. They require a separate budget
and registration before their test results are inspected.

## Local orchestration and dependencies

Continue using [run_parallel.py](experiments/local/run_parallel.py), one gateway
and ledger per cell, dependency ordering, and completion markers.

* Start with at most four concurrent cells, 32 evaluation workers per cell, and
  gateway concurrency at least as large as the maximum concurrent demand.
  Measure memory and responsiveness before increasing either setting.
* Use one account-wide `pace_rates: {all: 550}` as the previous measured upper
  starting point, not a new ARC throughput claim. Begin calibration at 200 calls
  per minute account-wide and raise only if latency and rate-limit errors allow.
* All simultaneous DROP and ARC runs must share the same results root and pace
  slot files. Separate result roots create separate pace and spend counters.
* Retain per-call retries and authentication/budget holds. Provider failures must
  halt or invalidate an evaluation, never silently become wrong ARC answers.
* Start with a 14,400-second evaluation timeout under contention, then calibrate
  against the expensive feedback seeds. Count queue time; do not mistake it for
  a bad design. Keep the laptop on AC with its lid open.

Production dependency order:

```text
offline gate -> paid smoke -> validation screen -> freeze worker, prompts, budget
    -> selected-worker baseline + stock-seed cache -> 8 searches
    -> frozen validation selections -> attribution / effort / transfer
```

Use proposed IDs `cpa_search_<designer>_<worker>_<seq|batch3>_<a|b>` and groups
`arc_gate`, `arc_screen`, `arc_search`, `arc_controls`, and `arc_transfer`.
Declare `after:` dependencies explicitly, including test-only source archives.
Do not launch all groups together before the manual screen/budget decision.

After implementation, these are the offline validation commands:

```bash
.venv/bin/python experiments/tests/search_e2e.py arc
.venv/bin/python experiments/tests/copilot_gateway_test.py
.venv/bin/python experiments/tests/copilot_e2e.py
.venv/bin/python experiments/tests/search_e2e.py drop
```

After cells exist, inspect each group's dependency dry-run and each smoke cell's
runner dry-run before paid execution. For example:

```bash
.venv/bin/python experiments/local/run_parallel.py --group arc_search --dry_run
```

The groups, `arc_report.py` and the ARC test coverage now exist, and the offline
commands above pass. ARC search groups refuse to run while `selection_arc` is unset.

## Proposed budget and stop rules

Request a 12,000-credit ARC tranche ($120), not authorization to spend it now:

| Allocation                      | Credit ceiling |
|---------------------------------|----------------|
| Provider gate and smoke          | 500            |
| Validation screen               | 1,500          |
| Eight searches and core testing | 7,000          |
| Attribution and rerun controls  | 1,500          |
| Secondary effort/transfer/random | 1,500          |
| Total                           | 12,000         |

The DROP findings report 12,613 credits already spent, leaving 37,387 of the
original 50,000. Reconcile actual ledgers immediately before approval. The
global guard was 21,000, so it could not accommodate the full proposed tranche.
Any approved update must cap total shared-root spend at reconciled prior spend
plus 12,000, never above the campaign budget. Do not blindly add 12,000 to the
existing cap or split results roots to evade accounting. Applied 2026-11-03:
ledgers reconciled to 12,613, and `global_max_credits` was set to 24,613.

Set per-cell caps from measured screen/smoke usage and project total spend before
A2. The allocation is a ceiling, not a cost prediction. If the eight-search core
plus mandatory controls cannot fit, stop for approval of a revised registration;
do not quietly shorten searches, drop replicates, or omit difficult tasks.
Cut secondary arms first. Preserve completed partial archives and label
budget-halted cells incomplete rather than treating them as successful searches.

## Analysis and decision rules

* Report paired accuracy differences with 95% task-cluster bootstrap intervals:
  reshape the pass-major vector to five passes by task, average within task,
  then resample the 60 paired task identities. Use 10,000 resamples with a fixed
  analysis seed. Apply the same grouping to validation's 20 tasks.
* Keep each search replicate visible. Do not pool searches into 480 independent
  tasks, select a winner by test score, or infer designer rankings from two runs.
* A practical ARC replication requires at least six of eight selected designs
  to gain at least five percentage points over the validation-selected fixed
  comparator. Report all intervals and comparator-specific results, including
  failures to meet that threshold; this is not a multiple-testing-adjusted claim.
* Call the result evidence for improved scaffolding only if it survives the
  direct-grid/format controls and is not explained by designer-only solving.
  Show the compute-matched controls before attributing gains to architecture.
* Treat batch-versus-sequential comparisons as descriptive with two replicates.
  Report best/median validation, selected test accuracy, duplicate proposals,
  time, spend, and failed attempts. Do not claim equivalence from a nonsignificant
  difference.
* Report calls, tokens, credits, latency, code size, depth, example-feedback use,
  routing/early stopping, and the validation-test gap per design. Separate search
  cost from deployment cost, and show cost-accuracy Pareto plots.
* Scan for known ADAS designs and task-specific code. Public-task contamination,
  hosted-model drift, inert temperature, service nondeterminism, and uncertainty
  in output-limit enforcement remain explicit limitations.

## Deliverables and completion gate

Implementation should produce ARC-only configuration additions, the shared runner
and ARC search extensions, focused offline tests, and an ARC-aware report.
Keep raw archives, provenance, outcomes, and ledgers in
`experiments/results_copilot/cpa_*/`; place generated analysis under
`experiments/results_copilot/_analysis/arc/`.

Publish `findings_copilot_arc.md` only after execution, with the frozen screen
decision, all eight search rows, control comparisons, zero-worker attribution,
costs, deviations, and incomplete cells. Update the local Copilot section of
[README.md](README.md) when commands become runnable.

Completion requires all required cells and controls to finish, ledger totals to
reconcile, test selection to be validation-only, and task-clustered analysis to
reproduce the reported numbers. If the screen has no eligible worker, a complete
screen report and the recorded stop decision are the valid outcome.
