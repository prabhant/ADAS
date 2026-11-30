---
title: ADAS on GitHub Copilot models, GPT-6 Luna replication findings
description: Results of the pre-registered replication of the Copilot arm's DROP study with GPT-6 Luna as the worker, two designers, sequential and batch search, and the controls that explain them
ms.date: 2026-11-24
ms.topic: reference
---

## Summary

The replication pre-registered on 2026-10-30 ("Replication with GPT-6 Luna" in
[experimental_plan_copilot.md](experimental_plan_copilot.md)) is complete. Every cell
finished and nothing on the cut list was cut. The gate and the whole group ran in about
8 hours on 2026-10-30/31 and spent 3,842 AI credits ($38.42) of the 12,000 allotted.

* The headline replicates. All 8 designer searches (2 designers x 2 search modes x 2
  replicates) selected a design at least 5 points above Self-Consistency on test: +5.9
  to +25.4 points, every interval above zero. Random recombination with no designer
  again found nothing (-0.3 points).
* So does the explanation: the gain is answer format. No searched design beats CoT told
  to answer in the F1 metric's own form (format-CoT, one call, 94.0%). The best two are
  level with it (-0.2 and -0.7, intervals include zero); the other six are 4 to 19
  points below it.
* The designer decides how much of the format gain a search recovers. Claude Haiku 5.5,
  designing for GPT-6 Luna, reached 90 to 94% in 3 of 4 searches. GPT-6 Luna designing
  for itself, the faithful ADAS setup, stopped at 75 to 81% in all four, 13 to 19 points
  below format-CoT. Every Haiku search beat every GPT-6 Luna search on test.
* The GPT-6 Luna designs remove part of CoT's answer-format loss and leave the rest. Each
  selection scores zero on 43 to 46 of the 300 test questions; plain CoT also scores zero
  on 37 to 41 of those, and format-CoT answers 34 to 38 of them exactly. The GPT-6 Luna
  selections read for this report ask for a "concise" answer, never for bare digits
  without units. The Haiku designs that match format-CoT end with a call that strips
  units and copies spans verbatim.
* Batch search (3 proposals per round from one archive snapshot) did as well as
  sequential search at 15 designs, with no near-duplicate proposals within a round, in
  under half the search time (confounded by the shared pace).
* Effort and transfer repeat the Haiku study. High effort adds 3.1 points to GPT-6
  Luna's plain CoT but nothing once the answer format is right. The GPT-6 Luna
  self-design keeps its lead over Self-Consistency on Claude Haiku 5.5 and GPT-5.6 Luna
  and stays below format-CoT on both (-3.0 and -14.8).
* Runs vary far more than re-runs (Q8). Selected test ranges from 74.7 to 93.9% across
  the 8 searches (SD 6.8 points), against a 1.3-point spread for three format-CoT runs.
  The two Haiku sequential replicates differ by 11.8 points.

Raw data: `experiments/results_copilot/cpl_*`, the GPT-6 Luna validation baselines
(`cp1_baseline_cot_drop_gpt-6-luna`, `cp3_effort_baseline_drop_gpt-6-luna_low` and
`_high`), and the gate probes in `_probes/`. Tables:
`python experiments/local/replication_report.py` (numbers saved in
`_analysis/luna/report.json`); figures and the Phase 4 layers in `_analysis/luna/`.

## Design as run

* Worker: GPT-6 Luna at default effort, on DROP, with the Haiku study's 128 validation
  and 300 test questions, seed archive and lean test (the seven seeds and the five best
  designs by validation).
* Designers: GPT-6 Luna (designing for itself, never used as a designer before) and
  Claude Haiku 5.5 (designing for GPT-6 Luna). Both are informed designers, told GPT-6
  Luna's validation CoT: 63.4% F1 (128 x 5, 95% CI 60.5 to 66.3%).
* Modes, 15 designs each: sequential (each proposal sees every earlier result) and
  batch3 (3 proposals per round from one archive snapshot, designed and evaluated
  concurrently, 5 rounds). Two replicates of each designer x mode: 8 searches.
* Controls: CoT and format-CoT on test twice; random recombination (40 generations);
  worker effort low and high (validation baselines, re-tests, and one 15-generation
  self-design search at each); transfer of self-design replicate a's selection to Claude
  Haiku 5.5 and GPT-5.6 Luna.
* All cells ran side by side with `run_parallel.py --group luna` under one account-wide
  pace of 550 call starts per minute (`pace_rates: {all: 550}`): about 242,500 model
  calls.

Selection is by validation only (best validation, earliest generation on ties). Every
interval is a 95% paired bootstrap over the 300 test questions.

## Gate (L0)

### Throughput: one rate limit per account

| Probe                                     | In flight | Requests | Calls/min | p50 latency | Rate-limited | Other errors |
|-------------------------------------------|-----------|----------|-----------|-------------|--------------|--------------|
| GPT-6 Luna alone                          | 64        | 256      | 583       | 5.3 s       | 0            | 0            |
| GPT-6 Luna alone                          | 128       | 512      | 1,051     | 5.7 s       | 0            | 0            |
| GPT-6 Luna alone                          | 192       | 768      | 1,005     | 8.4 s       | 0            | 0            |
| GPT-6 Luna alone, sustained               | 64        | 1,536    | 557       | 6.4 s       | 0            | 454          |
| GPT-6 Luna, with Claude Haiku 5.5 at once | 128       | 1,024    | 452       | 9.5 s       | 263 (26%)    | 0            |
| Claude Haiku 5.5, with GPT-6 Luna at once | 64        | 512      | 245       | 7.9 s       | 127 (25%)    | 0            |

* GPT-6 Luna alone ran at 560 calls per minute sustained and about 1,050 in 30-second
  bursts with no rate-limit errors. Run together, the two models each drew about 25%
  rate-limit errors at about 700 calls per minute combined, so the providers share one
  account limit. The group therefore ran under a single `all` pace of 550 per minute.
* The sustained probe returned 454 errors that were not rate limits; the probe summary
  does not record their kind. The group's ledgers show no such burst (below).
* Rate-limited calls were not billed. Across the group, 1,019 calls ended in a
  rate-limit error and were charged 0 credits (Claude Sonnet 5.5's were billed in Phase
  3.2). Four more ended in a transient "Execution failed" error.

### Smoke searches

| Cell                              | Designer, mode                   | Designs (attempts) | Calls | Credits |
|-----------------------------------|----------------------------------|--------------------|-------|---------|
| cpl_smoke_seq_gpt-6-luna          | GPT-6 Luna, sequential           | 2 (2)              | 502   | 7.5     |
| cpl_smoke_batch3_claude-haiku-5.5 | Claude Haiku 5.5, one round of 3 | 3 (3)              | 617   | 10.9    |

Both passed. In the group itself every search produced its 15 designs in 15 attempts
(random recombination: 40 in 41), so neither designer lost a generation to invalid code.

## Reference agents and the noise floor

| Cell                                | CoT   | Format-CoT |
|-------------------------------------|-------|------------|
| cpl_formatcot_drop_gpt-6-luna       | 70.2% | 94.0%      |
| cpl_formatcot_drop_gpt-6-luna_rerun | 70.2% | 94.2%      |
| cp3_transfer_drop_gpt-6-luna (3.4)  | 69.7% | 92.9%      |

* Format-CoT scores within 1.3 points across three runs, and adds about 24 points to
  CoT. That gain is twice Claude Haiku 5.5's (+12.1): GPT-6 Luna loses more to answer
  format.
* The seven seed agents score 67.2 to 73.3% on the same questions across the search
  cells, with Dynamic Assignment of Roles highest in every cell.
* Format-CoT costs about 0.013 credits per question (one call).
* The 300 test questions are easier for GPT-6 Luna than the 128 validation questions (CoT
  70.2% against 63.4%), and every selected design scores higher on test than on
  validation. Comparisons are within the test set.

## Designer searches (comparisons 1, 2 and 9)

| Mode   | Designer         | Rep | Selected (gen)                                             | Validation | Test  | vs SC [95% CI]       | vs format-CoT [95% CI] | Calls/q | Credits/q | Credits |
|--------|------------------|-----|------------------------------------------------------------|------------|-------|----------------------|------------------------|---------|-----------|---------|
| seq    | GPT-6 Luna       | a   | Answer-Type Contract with Conditional Repair (10)          | 73.3%      | 80.7% | +11.6 [+9.1, +14.2]  | -13.3 [-17.5, -9.4]    | 1.0     | 0.012     | 182     |
| seq    | GPT-6 Luna       | b   | Question Contract Parsing (3)                              | 76.5%      | 78.2% | +9.7 [+6.7, +12.8]   | -15.8 [-20.0, -11.9]   | 2.0     | 0.025     | 223     |
| seq    | Claude Haiku 5.5 | a   | Counterfactual Falsification over Typed Extraction (13)    | 87.3%      | 93.4% | +24.4 [+20.3, +28.5] | -0.7 [-2.9, +1.6]      | 7.0     | 0.133     | 509     |
| seq    | Claude Haiku 5.5 | b   | Typed Route with Blind Round-Trip Verification (6)         | 80.7%      | 81.6% | +12.8 [+9.5, +16.2]  | -12.4 [-16.2, -8.7]    | 5.0     | 0.078     | 377     |
| batch3 | GPT-6 Luna       | a   | Disagreement-Triggered Two-View Arbitration (14)           | 68.2%      | 74.7% | +5.9 [+3.5, +8.3]    | -19.3 [-23.4, -15.3]   | 2.2     | 0.024     | 188     |
| batch3 | GPT-6 Luna       | b   | Adaptive Query-Contract Executor (12)                      | 75.8%      | 80.2% | +12.1 [+9.2, +15.0]  | -13.8 [-18.2, -9.6]    | 2.0     | 0.026     | 212     |
| batch3 | Claude Haiku 5.5 | a   | Plan-Guided Solver Panel with Format-Safe Adjudication (4) | 87.6%      | 90.1% | +20.8 [+16.7, +25.1] | -3.9 [-6.7, -1.3]      | 6.0     | 0.116     | 455     |
| batch3 | Claude Haiku 5.5 | b   | Strategy-Diversified Evidence Verifier (4)                 | 88.7%      | 93.9% | +25.4 [+21.4, +29.5] | -0.2 [-2.4, +2.1]      | 5.0     | 0.076     | 479     |

1. Headline: replicates. 8 of 8 searches are at least +5 points over Self-Consistency
   (the rule asked for most of the 8), and +3.8 to +23.6 over CoT in the same cell.
2. Format: replicates. 8 of 8 intervals against format-CoT include zero or lie below it.
   Only two include zero (Haiku sequential a, Haiku batch b); the other six lie wholly
   below, by 3.9 to 19.3 points. The two that reach format-CoT cost 6 to 11 times as
   much per question.
3. Replicate variance is in its own section below.

## Where the gap to format-CoT comes from

DROP F1 gives partial credit for a right answer with extra or missing tokens ("5 yards"
against "5" scores 0.67), and zero when a numeric gold answer's number is not among the
prediction's number tokens (`_match_numbers_if_present` in `_drop/utils.py`) or no tokens
overlap. Splitting each selected design's 300 test scores by kind:

| Agent                          | Mean F1 | Exact | Partial | Zero  | Points lost to partial | Points lost to zero |
|--------------------------------|---------|-------|---------|-------|------------------------|---------------------|
| CoT                            | 70.2    | 46.7% | 39.3%   | 14.0% | 15.8                   | 14.0                |
| Format-CoT                     | 94.0    | 90.0% | 5.7%    | 4.3%  | 1.6                    | 4.3                 |
| GPT-6 Luna, seq a              | 80.7    | 72.0% | 13.7%   | 14.3% | 5.0                    | 14.3                |
| GPT-6 Luna, seq b              | 78.2    | 66.3% | 18.3%   | 15.3% | 6.5                    | 15.3                |
| GPT-6 Luna, batch3 a           | 74.7    | 57.7% | 27.3%   | 15.0% | 10.3                   | 15.0                |
| GPT-6 Luna, batch3 b           | 80.2    | 72.3% | 12.7%   | 15.0% | 4.8                    | 15.0                |
| Claude Haiku 5.5, seq a        | 93.4    | 89.3% | 6.0%    | 4.7%  | 2.0                    | 4.7                 |
| Claude Haiku 5.5, seq b        | 81.6    | 71.0% | 17.3%   | 11.7% | 6.7                    | 11.7                |
| Claude Haiku 5.5, batch3 a     | 90.1    | 84.7% | 9.0%    | 6.3%  | 3.6                    | 6.3                 |
| Claude Haiku 5.5, batch3 b     | 93.9    | 89.7% | 6.3%    | 4.0%  | 2.1                    | 4.0                 |
| Random recombination, selected | 69.3    | 44.7% | 41.7%   | 13.7% | 17.1                   | 13.7                |

CoT and format-CoT are from `cpl_formatcot_drop_gpt-6-luna`; the re-run gives the same
split within 2 points.

* CoT loses about 30 points, half to partial credit and half to zero-scored answers.
  Format-CoT recovers most of both.
* The GPT-6 Luna selections recover 35 to 70% of the partial-credit loss and none of
  the zero-scored loss: 14.3 to 15.3% zeros against CoT's 14.0%.
* The zeros are the same questions. CoT's zero-scored questions are stable across
  re-runs (39 shared between runs of 42 and 44), and the GPT-6 Luna selections fail on
  nearly the same ones:

| Selection                  | Zero-scored | Also zero for CoT (same cell) | Answered exactly by format-CoT |
|----------------------------|-------------|-------------------------------|--------------------------------|
| GPT-6 Luna, seq a          | 43          | 37                            | 34                             |
| GPT-6 Luna, seq b          | 46          | 39                            | 36                             |
| GPT-6 Luna, batch3 a       | 45          | 39                            | 35                             |
| GPT-6 Luna, batch3 b       | 45          | 41                            | 38                             |
| Claude Haiku 5.5, seq a    | 14          | 8                             | 5                              |
| Claude Haiku 5.5, seq b    | 35          | 27                            | 26                             |
| Claude Haiku 5.5, batch3 a | 19          | 11                            | 10                             |
| Claude Haiku 5.5, batch3 b | 12          | 8                             | 5                              |

Format-CoT itself scores zero on 13 and 11 questions in its two runs (9 shared), and on 7
to 10 of each selection's zero-scored questions. The rest of each GPT-6 Luna selection's
zeros, 34 to 38 questions, are ones the one-line format instruction answers exactly.

The designs themselves show why. Read side by side, the selected designs differ in the
instruction attached to the call whose answer is returned:

* The three GPT-6 Luna selections read here (sequential a and b, batch b) analyse the
  question first (its target, operation and expected answer type) and then solve it.
  Sequential a classifies the answer type and spends a repair call only when the answer
  does not fit the type; its number check accepts number words and comma-grouped
  numbers. The final instructions ask to "Put only the concise answer in response"
  (sequential a), "Put only a concise final response in response" (batch b), and
  "preserve names, numbers, dates, and units ... Return only the concise response"
  (sequential b). GPT-6 Luna diagnosed answer form as the problem, but as answer type,
  not as the surface form the metric scores.
* The Haiku selections that reach format-CoT spell the surface form out in the last
  call. Sequential a ends with a "Format Normalizer" (written with `temperature=0.0`,
  though the Copilot SDK ignores `temperature` and serves the provider default): "Remove
  units, currency symbols, labels, and surrounding words. Keep any span exactly as it
  appears in the passage." Batch b's adjudicator: "a plain number without units or
  commas, a date, or a span copied verbatim from the passage."
* Haiku sequential b, the Haiku search that stayed 12 points below format-CoT, asks its
  type specialist for "only the final number", but its final adjudicator says only
  "Output only the single final answer".

Test answers are not logged, only per-question F1, so this locates the failures without
showing the text the designs produced.

## Designer: GPT-6 Luna versus Claude Haiku 5.5 (comparison 3)

| Designer         | Mode   | Selected test (a, b) | Median validation (a, b) | Above best seed (a, b) | Answer-format cues (a, b) | Selection calls/q (a, b) |
|------------------|--------|----------------------|--------------------------|------------------------|---------------------------|--------------------------|
| GPT-6 Luna       | seq    | 80.7%, 78.2%         | 66.5%, 67.0%             | 8, 8                   | 4/15, 1/15                | 1.0, 2.0                 |
| GPT-6 Luna       | batch3 | 74.7%, 80.2%         | 60.8%, 65.6%             | 2, 7                   | 5/15, 4/15                | 2.2, 2.0                 |
| Claude Haiku 5.5 | seq    | 93.4%, 81.6%         | 84.2%, 77.0%             | 14, 14                 | 15/15, 1/15               | 7.0, 5.0                 |
| Claude Haiku 5.5 | batch3 | 90.1%, 93.9%         | 82.7%, 81.7%             | 15, 15                 | 13/15, 12/15              | 6.0, 5.0                 |

"Above best seed" counts designs over the best seed's validation score, 65.9%
(Dynamic Assignment of Roles). "Answer-format cues" is the Phase 3.1 keyword scan
(digits, verbatim, normalise, shortest, only the answer and similar) over each design's
code; it is a coarse signal that misses phrasings such as "only the final number".

* The designers separate cleanly. Haiku's worst search (81.6% test, 77.0% median
  validation) is above GPT-6 Luna's best (80.7%, 67.0%). Mean selected test: 89.8%
  against 78.5%.
* Most GPT-6 Luna designs stay in the seed range: median validation 60.8 to 67.0%
  against the best seed's 65.9%, and 2 to 8 of 15 designs above it. Haiku has 14 or 15
  of 15 above it in every search.
* GPT-6 Luna is a reliable designer that proposes cheap designs: 60 designs in 60
  attempts with none abandoned, selections of 1 to 2.2 calls and 0.012 to 0.027 credits
  per question (Haiku: 5 to 7 calls, 0.077 to 0.137). Its four searches cost 804
  credits, Haiku's 1,820.
* Designing for the target worker beats transferring a design made for another worker,
  when the search finds the format instruction. Against Haiku's own Phase 2 design moved
  to GPT-6 Luna (83.3%, Phase 3.4):

| Haiku-for-GPT-6-Luna search | Selected test | Minus the transferred design [95% CI] |
|-----------------------------|---------------|---------------------------------------|
| seq a                       | 93.4%         | +10.1 [+5.7, +14.6]                   |
| seq b                       | 81.6%         | -1.6 [-5.2, +2.0]                     |
| batch3 a                    | 90.1%         | +6.8 [+2.3, +11.5]                    |
| batch3 b                    | 93.9%         | +10.6 [+6.4, +14.9]                   |

## Batch versus sequential search (comparison 4)

| Designer         | Mode   | Rep | Best val | Median val | Above best seed | Selected test | Within-round similarity | Near-duplicates | Consecutive similarity | Search hours |
|------------------|--------|-----|----------|------------|-----------------|---------------|-------------------------|-----------------|------------------------|--------------|
| GPT-6 Luna       | seq    | a   | 73.3%    | 66.5%      | 8               | 80.7%         | -                       | -               | 0.23                   | 2.7          |
| GPT-6 Luna       | seq    | b   | 76.5%    | 67.0%      | 8               | 78.2%         | -                       | -               | 0.21                   | 2.7          |
| GPT-6 Luna       | batch3 | a   | 68.2%    | 60.8%      | 2               | 74.7%         | 0.16                    | 0               | 0.16                   | 1.1          |
| GPT-6 Luna       | batch3 | b   | 75.8%    | 65.6%      | 7               | 80.2%         | 0.18                    | 0               | 0.20                   | 1.3          |
| Claude Haiku 5.5 | seq    | a   | 87.3%    | 84.2%      | 14              | 93.4%         | -                       | -               | 0.40                   | 4.4          |
| Claude Haiku 5.5 | seq    | b   | 80.7%    | 77.0%      | 14              | 81.6%         | -                       | -               | 0.54                   | 3.9          |
| Claude Haiku 5.5 | batch3 | a   | 87.6%    | 82.7%      | 15              | 90.1%         | 0.30                    | 0               | 0.39                   | 1.7          |
| Claude Haiku 5.5 | batch3 | b   | 88.7%    | 81.7%      | 15              | 93.9%         | 0.46                    | 0               | 0.54                   | 1.7          |

Similarity is the `difflib` ratio between design codes; a near-duplicate is above 0.9.
Search hours run from the first call to the last designer call, without the test phase.

* No accuracy cost is detectable. Haiku's batch selections score 90.1 and 93.9% against
  93.4 and 81.6% sequential; GPT-6 Luna's 74.7 and 80.2% against 80.7 and 78.2%. The
  spread between replicates within a mode is as large as the gap between modes.
* Proposing three designs from one snapshot did not make the designers repeat
  themselves: no near-duplicates in any round, and within-round similarity below the
  similarity of consecutive sequential designs by the same designer.
* Batch searches finished their design phase in 1.1 to 1.7 hours against 2.7 to 4.4.
  Every cell shared one pace and batch cells evaluate three designs at once, so they drew
  more of it; this is not a clean speed-up.
* With two replicates per arm, the comparison rules out only a large batch penalty.

## Best of two replicates (comparison 5)

| Mode   | Designer         | Chosen replicate (on validation) | Test  | vs format-CoT [95% CI] |
|--------|------------------|----------------------------------|-------|------------------------|
| seq    | GPT-6 Luna       | b                                | 78.2% | -15.8 [-20.0, -11.9]   |
| seq    | Claude Haiku 5.5 | a                                | 93.4% | -0.7 [-2.9, +1.6]      |
| batch3 | GPT-6 Luna       | b                                | 80.2% | -13.8 [-18.2, -9.6]    |
| batch3 | Claude Haiku 5.5 | b                                | 93.9% | -0.2 [-2.4, +2.1]      |

* Validation picks the better test replicate in 3 of 4 pairs. For GPT-6 Luna sequential
  it picks b (76.5% validation, 78.2% test) over a (73.3%, 80.7%).
* Two Haiku searches, chosen on validation, end level with format-CoT, for about 900
  credits of search against about 4 credits to run format-CoT on the 300 test questions.
  Two GPT-6 Luna searches end 14 to 16 points below it.

## Random recombination, no designer (comparison 6, Q7)

| Worker                       | Designs | Above seed mean | Above best seed | Best validation | Best seed validation | Selected test | vs SC [95% CI]    | vs format-CoT [95% CI] | Answer-format cues |
|------------------------------|---------|-----------------|-----------------|-----------------|----------------------|---------------|-------------------|------------------------|--------------------|
| GPT-6 Luna (this round)      | 40      | 21              | 0               | 65.6%           | 65.9%                | 69.3%         | -0.3 [-2.2, +1.6] | -24.7 [-29.0, -20.6]   | 0/40               |
| Claude Haiku 5.5 (Phase 3.1) | 40      | 18              | 0               | 78.3%           | 78.5%                | 79.6%         | -1.8 [-4.7, +1.2] | -15.2 [-18.9, -11.6]   | 0/40               |

Replicates. Recombination never leaves the seed range: its best design sits just under
the best seed on validation, and its selection (11 calls and 0.147 credits per question)
scores like the seeds on test. The gain in every designer search is the designer's.

## Worker effort (comparison 7, Q4)

GPT-6 Luna's validation CoT (128 x 5) is 62.9%, 63.4% and 63.3% at low, default and high
effort. On the 300 test questions, with no search:

| Agent                         | Low   | High  | High minus low [95% CI] |
|-------------------------------|-------|-------|-------------------------|
| Chain-of-Thought              | 68.5% | 71.6% | +3.1 [+1.0, +5.3]       |
| Format-CoT                    | 94.7% | 95.0% | +0.3 [-1.0, +1.7]       |
| Self-design seq a's selection | 79.8% | 80.5% | +0.7 [-1.4, +2.9]       |

The pre-registered effort searches, GPT-6 Luna designing at default effort with the
worker at low or high effort for every call, each compared with format-CoT at the same
effort:

| Worker effort      | Best val     | Median val   | Selected (gen)                       | Test         | vs SC [95% CI]     | vs format-CoT [95% CI] | Credits/q    |
|--------------------|--------------|--------------|--------------------------------------|--------------|--------------------|------------------------|--------------|
| Low                | 69.1%        | 66.5%        | Typed Question Operator Compiler (5) | 76.3%        | +8.2 [+5.6, +10.9] | -18.4 [-22.5, -14.5]   | 0.026        |
| Default (seq a, b) | 73.3%, 76.5% | 66.5%, 67.0% | see above                            | 80.7%, 78.2% | +11.6, +9.7        | -13.3, -15.8           | 0.012, 0.026 |
| High               | 67.1%        | 63.3%        | Operation-Routed DROP Solver (3)     | 72.5%        | +2.8 [+0.2, +5.2]  | -22.5 [-26.7, -18.5]   | 0.030        |

* Unlike Claude Haiku 5.5 (+0.5), GPT-6 Luna's plain CoT gains 3.1 points from high
  effort on test, though not on validation. Format-CoT and the self-design gain nothing.
  The format instruction is worth 23 to 26 points at each effort; effort is worth 3, and
  only while the format is wrong.
* Both effort searches repeat the default pattern: above Self-Consistency and 18 to 23
  points below format-CoT. With one search per level, the 3.8-point gap between them is
  within the spread of GPT-6 Luna's replicates (2.5 to 5.5 points), so it is not an
  effect of effort.
* Answer to Q4 for GPT-6 Luna on DROP: effort helps plain prompting a little and changes
  nothing that search finds.

## Transfer of the self-design (comparison 8, Q5)

Sequential replicate a's selection (Answer-Type Contract with Conditional Repair, about
one call per question), designed by and for GPT-6 Luna:

| Worker              | Design | CoT   | SC    | Format-CoT | Design vs SC [95% CI] | Design vs format-CoT [95% CI] |
|---------------------|--------|-------|-------|------------|-----------------------|-------------------------------|
| gpt-6-luna (source) | 80.7%  | 68.9% | 69.1% | 94.0%      | +11.6 [+9.1, +14.2]   | -13.3 [-17.5, -9.4]           |
| claude-haiku-5.5    | 91.0%  | 79.6% | 80.9% | 94.0%      | +10.1 [+6.9, +13.4]   | -3.0 [-5.2, -0.9]             |
| gpt-5.6-luna        | 78.2%  | 72.6% | 73.6% | 93.0%      | +4.6 [+1.7, +7.6]     | -14.8 [-19.3, -10.4]          |

The source row's CoT and SC are the seeds re-tested in the search cell; its format-CoT
is `cpl_formatcot_drop_gpt-6-luna`.

As in Phase 3.4, run in the other direction: the design's lead over the hand-designed
agents transfers, and its standing against the format control does not improve. It
scores higher on Claude Haiku 5.5 than on the worker it was designed for, and still 3
points below that worker's format-CoT.

## Replicate variance (comparison 9, Q8)

| Designer x mode           | Replicate a | Replicate b | Spread |
|---------------------------|-------------|-------------|--------|
| GPT-6 Luna, seq           | 80.7%       | 78.2%       | 2.5    |
| GPT-6 Luna, batch3        | 74.7%       | 80.2%       | 5.5    |
| Claude Haiku 5.5, seq     | 93.4%       | 81.6%       | 11.8   |
| Claude Haiku 5.5, batch3  | 90.1%       | 93.9%       | 3.8    |
| Format-CoT, three re-runs | 94.0%       | 94.2%       | 1.3    |

* Across the 8 searches the selected test SD is 6.8 points. Replicate pairs differ by 2.5
  to 11.8 points, 2 to 9 times the format-CoT re-run spread.
* The Haiku sequential pair repeats Phase 2's finding that the same designer and prompt
  can produce different kinds of design. All 15 of replicate a's designs carry
  answer-format cues; 1 of replicate b's does. Replicate b settled early on a "Typed
  Route" lineage (consecutive code similarity 0.54) whose final call never states the
  surface form.
* Validation does not separate close designs well. Haiku sequential b's five tested
  designs sit within 2.7 points on validation (78.0 to 80.7%) and spread 78.6 to 85.4%
  on test; the selection (81.6%) was not the best of them.

## Spend

| Item                                        | Credits |
|---------------------------------------------|---------|
| L0 gate smoke searches                      | 18      |
| L1 validation CoT baselines (three efforts) | 24      |
| L1 CoT and format-CoT on test, twice        | 15      |
| Sequential searches (4)                     | 1,290   |
| Batch searches (4)                          | 1,334   |
| Random recombination                        | 381     |
| Effort searches (2)                         | 521     |
| Effort re-tests (2)                         | 23      |
| Transfer (2)                                | 236     |
| Total                                       | 3,842   |

The total is 32% of the round's 12,000-credit cap. With the 8,724 credits of Phases 0
to 3 the Copilot arm had spent 12,566 credits ($125.66) at the end of this round, 25% of
the 50,000 budget. Totals come from every cell's `copilot_ledger.jsonl`
(`credits_charged`).

`_analysis/luna/report.json` records 3,824 credits (the gate excluded). Rerun today,
`replication_report.py` prints 3,850: it now includes the gate, and its baseline filter
also matches `cp1_baseline_cot_arc_gpt-6-luna`, an ARC cell (8 credits).

## Caveats and open items

* Time is confounded. Every cell drew on one account pace, so search hours compare
  shares of a pace, not designer or mode speed.
* One worker, one domain, two replicates per arm. Replicates come from service
  nondeterminism; there is no sampling seed, and the Copilot SDK ignores `temperature`
  (every seed and design call ran at the provider's default temperature).
* `Calls/q` and `Credits/q` in the designer search table now reflect actual test-set
  `test_resource` per question (previously `replication_report.py` read validation
  `resource`, which differed by ~1–3%).
* Test answers are not logged, only per-question F1, so the zero-score analysis shows
  where designs fail, not what they wrote. Logging the answer text in the test path would
  allow a direct error taxonomy.
* The answer-format cue scan is a keyword regex and only an indicator; the design
  descriptions above come from reading the selected designs' code.
* The repository credits code-executing designs only after the worker-free check
  (`experiments/analysis/worker_free_check.py`, an empty-answer stub worker), which has
  not been run on these cells. The six selections read for this report return the
  worker's answer; their code routes calls or checks an answer's type but never writes
  one, so the check should not change the numbers here. Pass `--results_root` as an
  absolute path and `--test_size 300`: the check runs `search.py` from `_drop/`, so a
  relative root fails.
