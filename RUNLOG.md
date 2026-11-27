# ADAS on Snellius - run log

Append-only. Newest entries at the bottom. If the connection drops, start here.

## How to resume

```bash
cd /home/psingh/ADAS
cat RUNLOG.md                           # what was done, what is pending
bash experiments/slurm/status.sh        # live state of the latest batch
```

SLURM jobs survive a dropped connection; only commands typed into the terminal
do not. Anything long-running is therefore submitted as a job, never run inline.

## State before batch 1 (2026-10-12)

- Code committed at `581ea1b` (scoring, accuracy statistic, port collisions,
  structured outputs, walltime handoff, e2e test, analysis fixes).
- Verified: sanity 00-03, 05, 06; Stage 0.5 baselines (job 26414481) valid.
- Stage 0.5 CoT accuracy on MGSM: mistral-7b 14.2%, phi-4 82.7%,
  qwen3.5-27b 81.2%, gpt-oss-20b low 86.2% / high 90.9%.
  phi-4 and qwen3.5-27b are statistically indistinguishable; three of four
  workers are near ceiling.
- Direction agreed: exploratory study. Broaden the designer (meta) axis across
  model families before deepening; pick a worker with headroom.

## Batch 1 plan (5 jobs, inspect before submitting more)

1. CPU end-to-end test of the search loop and analysis layer (rome)
2. stage0_smoke - first run of the production stage path (2 GPUs)
3. Worker screen - CoT baselines for candidate workers, MGSM and MMLU
4. Designer screen, 1-GPU designers - can each model design at all
5. Designer screen, 2-GPU designers - includes gpt-oss-120b, which also
   settles the tp=2 feasibility question the old sanity 04 probe was for

## Log

### 2026-10-12 - pre-flight findings (no GPU used)

- gpt-oss-120b weights as served are mxfp4, 65 GB -> tensor-parallel 2 fits.
  The "183 GB" that worried us was the whole repo including bf16 copies.
- gemma-3-12b-it and Llama-3.2-3B-Instruct: cache dirs exist but are empty to
  this account (license-gated). Dropped; Phi-3-mini stands in as the small model.
- Mixtral-8x7B: `refs/main` points at a snapshot with NO weights; the weights are
  in snapshot 1e637f2d... Served from that explicit path.
- Nemotron-3, Qwen3.5, Phi-3 all load natively under transformers 5.16; no
  --trust-remote-code (the repos' custom code may not even run on 5.x).
- Reasoning parsers in vLLM 0.28: qwen3, nemotron_v3, openai_gptoss. Thinking
  models need one as designers, or the JSON grammar forbids thinking before the
  first `{`. Enabled for the META role only, so worker baselines stay valid.

### 2026-10-12 - BUG FIXED: analysis fields leaked into the designer's prompt

`get_prompt` / `get_reflexion_prompt` serialised whole archive entries, so the
meta agent saw per-question vectors, other designs' reasoning traces and the
worker's identity. Effects had it run: blind-mode meta was not blind (Stage 1b
invalid), the method was no longer ADAS, and one generated design nearly doubled
the prompt (22.9k -> 43.6k chars), overflowing 32k-context designers within a few
generations. Now only thought/name/code/fitness/generation are shown (as stock
ADAS). e2e test now asserts no analysis field reaches the designer.

### 2026-10-12 13:37 - batch 1 submitted at commit 8b4068b

```
e2e_cpu	27933483
stage0_smoke	27933485
worker_screen	27933489
designers_1gpu	27933494
designers_2gpu	27933497
```

Inspect with: bash experiments/slurm/status.sh

### What to check before batch 2 (do not submit more until these are read)

| Job | Pass looks like | If it fails |
|---|---|---|
| e2e_cpu | ends `PASSED`, incl. "no analysis fields reach the designer" | code bug; fix before any search |
| stage0_smoke | `stage 0 complete`; budget has successes; read per-generation `wallclock_s` to cost Stage 1 | first full production path; read `.err` + `_serving_logs/` |
| worker_screen | 15 `s05s_*/cot_baseline.json`; want a worker at ~40-70% CoT | a failed task is a model that will not serve here |
| designers_1gpu / 2gpu | `screen_designers/<key>.json`; `usable_rate` = can it design at all (Q6) | per-model; gpt-oss-120b at tp=2 serving = feasibility answered |

Decisions batch 1 should settle: which worker (headroom), MGSM vs MMLU, which
designers go into the panel, whether gpt-oss-120b or nemotron-super is the
large designer.

Open, not blocking batch 1:
- Mixtral is both a designer candidate and the held-out judge. If it joins the
  panel, the judge must change (e.g. Qwen2.5-72B-Instruct, run separately).
- Meta output budget for 32k-context designers: prompt + max_tokens must fit;
  set per designer from the prompt_tokens the screen reports.

### 2026-10-12 - batch 1 inspected: mostly failed, five root causes

Results that did come back (numbers from job logs; the JSON files were lost, see 1):

| Worker CoT | MGSM | MMLU |
|---|---|---|
| mistral-7b | 14.2% (s05) | **46.4%** |
| phi-4 | 82.7% (s05) | 90.1% |
| qwen3.5-27b | 81.2% (s05) | 93.0% |
| qwen3-30b-a3b | 76.3% | 85.2% |
| nemotron-3-nano-30b | 75.5% | 87.2% |
| qwen3-14b | 13.3% (?) | 26.6% (? = chance) - suspicious, check samples |

| Designer | usable | agents | note |
|---|---|---|---|
| gpt-oss-20b | 6/6 | 3.2 | most varied; proposes code-execution designs |
| qwen3-14b | 6/6 | 3.8 | converges on verify-refine + self-consistency |
| qwen3-30b-a3b | 6/6 | 2.8 | equation/code-centred |
| nemotron-3-nano-30b | 5/6 | 2.2 | verbose (~6.6k tokens/proposal), 1 truncated |

Root causes:
1. Results landed in a login-node tmp dir: submit_batch1.sh used --export=ALL,
   which copied a stale `RESULTS_ROOT=$(mktemp -d)` from a verification command
   in the same terminal into every screen job. Never use --export=ALL.
2. e2e: `get_reflexion_prompt(None)` crashed after the prompt-leak fix, so no
   generation ever succeeded. The e2e test caught it (0 generated).
3. Every tp=2 model failed: vLLM imports flashinfer.comm at startup, and
   flashinfer/comm/fd_exchange.py uses `array.array[int]`, which needs
   Python 3.12; this env is 3.11.
4. qwen3.5-27b as designer: with the reasoning parser on, the health check's
   short JSON probe spent all tokens thinking -> content None -> "failed".
5. stage0_smoke: health_check wrote its report into a dir not yet created.
   Also: dead servers were polled for the full 2400 s (40 min) instead of
   failing fast - health check did not watch the server process.
Model-specific: mistral-7b-v0.3 tokenizer conversion error; phi-3 mini/medium
fail under transformers 5.x (longrope config missing
original_max_position_embeddings).

### 2026-10-12 - fixes for batch 1 failures (verified on CPU before resubmitting)

- health_check: watches the server process (zombie-aware via /proc) and fails
  in seconds instead of polling a dead server for 40 min; JSON probes now 4096
  tokens and use the production response_format json_schema; report dir created.
- get_reflexion_prompt(None) fixed in both domains (first generation).
- experiments/env/patch_env.sh: flashinfer fd_exchange.py gets
  `from __future__ import annotations` -> tp>=2 servers can start on Python 3.11.
  Applied to the conda env (no jobs were running). Re-run after any reinstall.
- No more --export anywhere: STAGE / screen group are positional args; results
  root only from ADAS_RESULTS_ROOT. submit_batch1.sh replaced by
  `submit_batch.sh <name>`.
- Dropped as not servable here: mistral-7b-v0.3, phi-3-mini, phi-3-medium.
  qwen3-14b dropped as a worker (empty answers), kept as a designer.

Worker screen NOT rerun: its numbers are recovered above. Key finding: the only
worker with headroom on either domain is mistral-7b on MMLU (46.4% CoT).

Next: batch1b = e2e, stage0_smoke, 1gpu designers (0-4, to recover the actual
designs), 2gpu designers (0-3). Same scope as batch 1, not new work.

### 2026-10-12 17:09 - batch1b submitted at commit 2be863d

```
e2e_cpu	27952332
stage0_smoke	27952334
designers_1gpu	27952339
designers_2gpu	27952342
```

Inspect with: bash experiments/slurm/status.sh

### 2026-10-12 - batch1b inspected: 9 of 11 tasks passed

- e2e PASSED, including "no analysis fields reach the designer".
- stage0_smoke COMPLETED: 2/2 generations succeeded first try; the full
  production path works. Cost signal: ~7.5k designer tokens and 10-43 s of
  worker evaluation per generation at 8 questions, ~6-7 worker calls/question.
- gpt-oss-120b serves at tp=2 (8 min incl. load) -> top designer is feasible.
- flashinfer patch confirmed: tp=2 models now start.

| Designer | usable | agents | dominant motifs |
|---|---|---|---|
| gpt-oss-120b | 5/6 | 3.2 | ensembling, critic loop |
| gpt-oss-20b | 4/6 | 3.5 | early exit, routing, verification, role specialisation |
| nemotron-3-nano-30b | 6/6 | 2.2 | critic loop, ensembling, early exit |
| qwen3-14b | 6/6 | 5.5 | majority voting, critic loop, decomposition |
| qwen3-30b-a3b | 6/6 | 2.8 | ensembling, verification |
| qwen3.5-27b | 5/6 | 4.4 | verification, ensembling, critic loop |
| qwen3.5-35b-a3b | 6/6 | 3.3 | critic loop, ensembling, routing, verification |

Unusable proposals are all real Python syntax errors (unterminated strings,
unmatched brace) - designer behaviour (Q6 data), which the search's debug loop
is there to repair. Not infrastructure.

Two failures:
- nemotron-3-super-120b: 128 GB loaded at ~34 s/shard (13m50s) from the shared
  filesystem; vLLM's engine-ready timeout is 600 s, so the API server gave up
  while loading. Its process stayed alive after the error, so the fail-fast
  PID check never fired and the job ran 50 min.
- mixtral-8x7b: its chat template rejects a system message (HTTP 400). The
  newer `main` snapshot's tokenizer template handles one; serve weights from
  the old snapshot with the tokenizer from the new one.

### 2026-10-12 18:51 - batch1c submitted at commit efcb48b

```
designers_2gpu	27963412
```

Inspect with: bash experiments/slurm/status.sh

### 2026-10-13 - batch1c complete; batch 1 done; writeup in findings.md

- batch1c: nemotron-3-super-120b (29 min, incl. ~14 min load) and mixtral-8x7b
  (with newer tokenizer) both completed. All 9 designers screened.
- Findings written up in `findings.md` (workers, designers, fixed bugs, cost,
  implications). Next batch not submitted - awaiting user decision on worker
  (recommend mistral-7b on MMLU), designer panel, and the judge if Mixtral stays.
- findings.md verified line by line against data. Corrections vs first draft:
  CIs clustered by question (phi-4 vs qwen3.5-27b +1.4 [-3.6, +6.6]); English-
  translation designs 8/47 from 5 designers (checked in code); batch 1's lost
  designer run is a valid replicate (same probe/prompt) and shows large
  run-to-run noise (qwen3-14b 3.8 -> 5.5 agents). Q8: active, not total,
  parameters may track design size - hypothesis only.
- Bookkeeping bug noticed: Stage 0.5 cot_baseline.json records `repeats: 1`
  though it holds 128 x 5 = 640 attempts. Not fixed yet.

### 2026-10-13 01:59 - batch2 submitted at commit 2113af9

```
mmlu_baseline	27980629
```

Inspect with: bash experiments/slurm/status.sh

### 2026-10-13 - decisions taken; batch2 contents

User decisions: worker = mistral-7b on MMLU; report designer size as BOTH total
and active params; Mixtral stays the held-out judge (not a designer; panel =
the 8 reasoning designers); rerun the Mistral MMLU baseline first.

Code changes at 2113af9 (before submitting batch2):
- BUG FIXED: worker_cot_baseline ignored the domain, so an MMLU search would
  have told the informed designer Mistral's MGSM number (14.2%). Lookup is now
  `s05_cot_<domain>_<worker>` for non-MGSM domains and refuses a file whose
  `domain` field does not match.
- New cell s05_cot_mmlu_mistral-7b (stage 0.5 index 8; 128 q x 5).
- Baseline JSONs now record `n_repreat` (fixes the misleading `repeats: 1`).
- models.yaml params_total/params_active are numbers (billions), one convention
  for all models: LM params incl. embeddings, excl. vision/MTP, counted from
  checkpoint headers. gpt-oss-20b 20.91/4.19, gpt-oss-120b 116.83/5.71 (OpenAI's
  3.6/5.1 exclude embeddings). Across the 8 designers log-total vs log-active
  r = -0.01. aggregate/attribution rows carry meta_params_total/_active.
- Mixtral roles -> [judge]; judge entry notes the model_path + tokenizer fix.

Found for the panel search (not yet fixed): designers with a 4096-token output
cap exceeded it in the screen - qwen3.5-35b 2/6 (up to 9.6k), nemotron-nano 2/6,
qwen3.5-27b 1/6. Raise their caps before searching.

When 27980629 finishes: `bash experiments/slurm/status.sh` shows the
s05_cot_mmlu_mistral-7b accuracy; expect ~46% (screen value 46.4%, 128 x 3).

### 2026-10-13 - batch2 inspected: baseline valid; answer-format issue found

- 27980629 COMPLETED in 2m44s. s05_cot_mmlu_mistral-7b = 47.2% (CI 43.3-51.1%),
  128 q x 5 (per-pass 45.3-49.2%). Consistent with the screen's 46.4%.
- 172/640 answers "error in q": no letter extracted, scored 0. Only 7 are failed
  calls (6 missing field, 1 JSON). The rest are format misses by the STOCK ADAS
  extractor (bare letter or "X)" only); example "D. Mass and acceleration".
  Systematic: 9 questions unparsed in all 5 passes, 61/128 in at least one.
  Accuracy among parsed answers 64.5%.
- Consequence: the search's fitness rewards format fixing as well as reasoning.
  Needs a user decision before the panel search: keep stock extractor
  (faithful ADAS) or accept "X." / "(X)" / "answer is X" and re-measure.

### 2026-10-13 13:55 - batch3 submitted at commit 9a043be

```
e2e_cpu	28003128
mmlu_baseline	28003131
```

Inspect with: bash experiments/slurm/status.sh

### 2026-10-13 - batch3 contents (user decisions on batch2 findings)

User decisions: accept more MMLU answer formats and re-measure; raise designer
output caps for qwen3.5-35b, qwen3.5-27b, nemotron-nano; all designers start
from the same evaluated seed archive.

Code at 9a043be:
- _mmlu/utils.extract_choice: bare letter, "(D)", "D.", "D) text", "D: text",
  "the answer is D", exact option text; stock "X)" rule last. Uppercase only,
  so "a"/"Apple" are never read as choices (29/29 unit cases incl. traps).
  Every miss (up to 200) is now saved in the baseline's samples for auditing.
- Old stock-extractor baseline moved to
  experiments/results/_superseded/s05_cot_mmlu_mistral-7b_stock_extractor_27980629.
- meta_max_output_tokens 12288 for the three designers (worker caps stay 4096).
- Shared seed cache at $RESULTS_ROOT/_seed_cache (all cells). New flags:
  --require_seed_cache (cell field require_seed_cache) refuses to evaluate seeds
  itself; --seeds_only (cell condition seed_eval) evaluates seeds then stops.
  Cache writes are atomic. e2e section F tests all three.
  The panel needs: one seed_eval cell first, then designer cells with
  require_seed_cache, chained by --dependency=afterok.

ADAS protocol (paper arXiv 2408.08435 + original code), for choosing ours:
30 iterations (ARC 25); ONE search run per domain, no repeated searches;
valid 128 / test 800 for MMLU, evaluated once (GPQA and ARC: 5 times);
debug up to 5 rounds in the paper (code default debug_max 3); seeds are 7
hand-designed agents; ~$300 per reasoning-domain run.

### 2026-10-13 14:38 - batch4 submitted at commit 9757607

```
e2e_cpu	28004675
panel_seeds	28004677
```

Inspect with: bash experiments/slurm/status.sh

### 2026-10-13 - batch3 e2e PASSED; user chose the ADAS protocol; batch4

- batch3 e2e 28003128 PASSED (4m19s) incl. section F (shared seed archive).
  Baseline re-measure 28003131 still PENDING at time of writing.
- User: "Follow ADAS". Panel = stage "panel" in cells.yaml: 30 generations,
  ONE run per designer, MMLU valid 128 / test 800, n_repreat 1, max_attempts 90,
  debug_max 3 (released code default; the paper says up to 5).
  Index 0 = pan_seeds_mistral-7b (seed_eval, 1 GPU); 1-5 = 1-GPU designers
  (2 GPUs with worker); 6-8 = 2-GPU designers (3 GPUs). Mixtral excluded (judge).
- Context: the archive prompt grows ~0.8-1.2k tokens per design -> ~30-41k by
  generation 30. Qwen3-14B / Qwen3-30B-A3B were served at 40,960 and would have
  overflowed (overflow = failed attempt, i.e. fewer generations). Designer role
  only: --hf-overrides rope_parameters YaRN x2 -> 65,536 (Qwen's documented
  method; vLLM config accepted offline; without it 65,536 is rejected, so a
  silent no-op is impossible). Caveat: static YaRN may slightly change short-
  context behaviour of these two designers. Others already >= 65,536.
- BUG FIXED (stock ADAS): evaluate() skipped a design whose test run raised, so
  on resume every later test result was matched to the wrong design. Now
  recorded with `test_error`. Test evaluation also stops at the walltime margin
  and maybe_resubmit resubmits until every design has a test record; it now
  keeps the job's --gpus/--cpus-per-task. e2e section G covers this.
- batch4 at 9757607: e2e 28004675, panel_seeds 28004677.
- NEXT: when 28003131 (baseline) and 28004677 (seeds) finish, inspect both, then
  `bash experiments/slurm/submit_batch.sh batch5` (8 designers; refuses to
  submit if the baseline or the shared seed archive is missing).

### 2026-10-13 22:56 - batch6 submitted at commit 5d9f1c2

```
e2e_cpu	28049888
mmlu_baseline	28049889
panel_seeds	28049890
```

Inspect with: bash experiments/slurm/status.sh

### 2026-10-13 22:50 - batch3/4 inspected; seed job failed; batch6

- 28003131 baseline (extractor v2): 54.7% (CI 50.8-58.6). 79/640 unreadable:
  75 free text incl. "D, Mass and acceleration" (letter + comma, not handled),
  4 empty. Moved to _superseded/s05_cot_mmlu_mistral-7b_extractor_v2_28003131.
- 28004675 e2e PASSED incl. section G (evaluation deadline/resume).
- 28004677 seeds FAILED after 6/7 seeds: "Dynamic Assignment of Roles" raised
  `'dict' object has no attribute 'lower'`. Mistral sometimes returns a nested
  JSON object for a field; the seed calls .lower() on it. Stock ADAS never hit
  this (GPT-3.5 returned strings). One crashing question fails the whole agent.
- FIX (5d9f1c2): LLMAgentBase converts every worker field to text (dict/list ->
  JSON text, null -> ""), applied identically to all designs. MMLU extractor
  also reads "D, text" and refuses multi-letter answers ("A, B or D", "A or B",
  "B/C"); 39/39 unit cases. Offline re-score of the saved misses: 56.6%; the
  43 left are "None of the above", refusals and multi-letter answers.
- Stale partial seed cache and its archive moved to _superseded/ so nothing
  computed under the old handling is reused. batch5 guard now requires all 7
  seeds in the cache, not just the file.
- batch6 at 5d9f1c2: e2e 28049888, mmlu_baseline 28049889, panel_seeds 28049890.
- NEXT: inspect all three, then `bash experiments/slurm/submit_batch.sh batch5`.

### 2026-10-14 01:23 - batch5 submitted at commit ec88ae3

```
designers_1gpu	28056328
designers_2gpu	28056329
```

Inspect with: bash experiments/slurm/status.sh

### 2026-10-14 01:25 - batch6 inspected (all OK); designer panel (batch5) submitted

- 28049889 baseline: s05_cot_mmlu_mistral-7b = 55.6% (CI 51.7-59.5), 53/640
  unreadable (was 172 with the stock extractor). This is the number the
  informed designers are told.
- 28049890 seeds: all 7 in the shared cache (valid 128, 1 pass):
  CoT 52.3, CoT-SC 58.6, Self-Refine 53.9, LLM Debate 58.6, Step-back 60.2,
  Quality-Diversity 55.5, Role Assignment 56.2. Unreadable 6-13 of 128 each.
- 28049888 e2e PASSED.
- batch5 at ec88ae3: designers_1gpu 28056328 (array 1-5: gpt-oss-20b,
  qwen3-14b, qwen3-30b-a3b, qwen3.5-27b, nemotron-nano; 2 GPU, 32 CPU) and
  designers_2gpu 28056329 (array 6-8: gpt-oss-120b, nemotron-super,
  qwen3.5-35b; 3 GPU, 48 CPU). 20 h each; resubmit themselves at the deadline.
- What to watch first: each task's .out shows "Initial Archive (cached)" x7
  (shared seeds used), then generation 1. The Qwen3 designers' server log must
  show max_model_len 65536 (YaRN); nemotron-super loads ~14 min.

### 2026-10-14 15:40 - designer panel (batch5) inspected

- All 8 tasks COMPLETED in 2-7 h (none hit the 20 h limit). Seeds loaded from
  the shared cache in every cell.
- Complete (30 generations): gpt-oss-20b, gpt-oss-120b, qwen3-14b, qwen3.5-27b.
- Incomplete, budget exhausted at 90 attempts:
  nemotron-nano 22, nemotron-super 24, qwen3.5-35b 23: context overflow every
  attempt from generations 23-25 (prompt 53-57k + output cap > 65,536).
  Archived designs add 1.7-2.6k tokens each, 2x the screen-based estimate.
  qwen3-30b-a3b 19: 71/170 designer calls truncated at the 4,096 output cap
  ("empty message body" 39, unterminated JSON 31).
- Result: no designer's selected design beats CoT-SC on the 800 test questions
  (-1.4 to +0.9, all CIs include 0). Best-validation 63-68% = best-of-30 noise
  on 128 questions (sim median 64.1%). Among 172 working designs val~test
  Spearman 0.59. Details in findings.md "Designer panel".
- NEXT (needs user decision): resume the 4 incomplete cells to 30 generations
  with max_model_len 131072 for nemotron-nano/super and qwen3.5-35b (native
  262k, no YaRN) and meta output cap 12288 for qwen3-30b-a3b; then CPU analysis.

### 2026-10-14 15:55 - batch7 submitted at commit e64318e

```
e2e_cpu	28082598
resume_1gpu	28082599
resume_2gpu	28082600
mgsm_screen	28082601
```

Inspect with: bash experiments/slurm/status.sh

### 2026-10-14 - user: "do step 1 and 3" -> batch7

Step 1, finish the panel (commit e64318e):
- meta_max_model_len 131072 for nemotron-nano, nemotron-super, qwen3.5-35b
  (native 262k; no YaRN; hybrid models need <=2.7 GB KV at 131k).
  meta_max_output_tokens 12288 for qwen3-30b-a3b (YaRN x2 at 65,536 kept, so its
  model behaviour is unchanged mid-run). Worker-role settings unchanged.
- Resumed cells keep their archive; preserve_run_logs copies the earlier
  per-run logs to part<N>_* in the same directory before the new job rewrites
  them (abandoned/overflow records of part 1 are kept). Analysis: token_usage
  and budget_summary must be summed over parts.
- Test evaluation: a crash on one question now scores that question wrong
  (counted in test_crashed_questions) instead of voiding the design's whole
  test score; search-time crashes still go to the debug loop as in ADAS.
  test_error entries are retried in place. This recovers 3 designs, incl.
  qwen3-30b's best. gpt-oss-20b (index 1) is re-run only for its test retry.
  Consistent with earlier scores: every design scored before had 0 crashes.
- e2e section H covers crash scoring and the retry.

Step 3, choose the next task: DROP/GPQA/ARC are not ported to the instrumented
pipeline, so screen workers on MGSM: the 7 seed agents on mistral-7b, phi-4,
qwen3-30b-a3b, nemotron-nano, qwen3.5-27b (stage mgsm_screen, panel settings:
valid 128, 1 pass), i.e. measure directly how much scaffolds add per worker.
The chosen worker's seed archive is then reused as is by an MGSM panel.

batch7: e2e 28082598; resume_1gpu 28082599 (array 1,3,5), resume_2gpu
28082600 (7,8), mgsm_screen 28082601 (0-4). All three afterok:e2e.

### 2026-10-14 17:11 - batch8 submitted at commit 966ed78

```
mgsm_baseline	28086604
designers_1gpu	28086605
designers_2gpu	28086606
```

Inspect with: bash experiments/slurm/status.sh

### 2026-10-14 17:19 - batch9 submitted at commit a50f5fa

```
e2e_cpu	28086789
drop_screen	28086790
```

Inspect with: bash experiments/slurm/status.sh

### 2026-10-14 - MGSM screen complete; MGSM panel (batch8); DROP ported (batch9)

MGSM worker screen (7 seed agents, valid 128, 1 pass), seeds >= CoT+5 points:
  qwen3-30b-a3b CoT 74.2 best 88.3 (5/6) | mistral-7b 10.9 / 28.1 (5/6) |
  qwen3.5-27b 82.8 / 91.4 (2/6) | phi-4 83.6 / 86.7 (0/6) | nemotron-nano 78.9 / 82.0 (0/6).
  -> worker for the MGSM panel: qwen3-30b-a3b (strongest broad scaffold gain).

batch8 at 966ed78: mgsm_baseline 28086604 (s05_cot_qwen3-30b-a3b, stage 0.5 idx 9,
  128 x 5) -> designers_1gpu 28086605 (panel_mgsm 0-4) + designers_2gpu 28086606
  (5-7), both afterok on the baseline. Same 8 designers and ADAS protocol;
  index 2 is the self-design cell (designer = worker = Qwen3-30B-A3B).
  Qwen3.5-27B designer context raised to 131072 (native; 8.6 GB KV).

batch9 at a50f5fa: DROP ported to the instrumented pipeline.
- _drop/search.py started as a copy of the reviewed _mmlu/search.py; only the
  data loading (load_drop()[1:-1], few-shot records excluded as in ADAS), the
  answer instruction (ADAS's) and scoring changed. DROP F1 is stored as 0-1.
- drop_prompt.py: worker documentation ("F1 score"), PROMPT_FIELDS leak fix,
  first-generation reflexion fix, LLMAgentBase uses WORKER_MODEL.
- BUG FIXED (stock ADAS DROP): bootstrap CI passed 0.025/0.975 to
  np.percentile (expects 0-100), so DROP "95% CIs" were the 0.025th-0.975th
  percentiles. Other domains were correct.
- e2e now runs for mgsm and drop (stub answers the gold span or "zzqx").
- e2e 28086789 -> drop_screen 28086790 (array 0-4, same 5 workers), afterok.
- Analysis note: DROP per-question scores are continuous F1, not 0/1; the
  behavioural layer's error-set (Jaccard) measures assume binary.

### 2026-10-14 23:10 - batch8 baseline + batch9 done; GPU jobs queued on priority

- 28086604 MGSM baseline s05_cot_qwen3-30b-a3b: 78.8% (CI 75.6-81.9), 128 x 5.
- 28086789 e2e PASSED for mgsm and drop.
- 28086790 DROP screen (F1, 7 seeds, valid 128): seeds >= CoT+5 points:
  qwen3-30b 0/6 (CoT 83.9 is the best), qwen3.5-27b 2/6 (CoT 83.2, CoT-SC 90.1),
  phi-4 0/6 (80.9), nemotron-nano 0/6 (83.3), mistral 1/6 (44.6; Debate 49.9;
  Step-back 25.1). Scaffolds barely help on DROP with modern workers (ADAS saw
  its largest gain there with GPT-3.5). No DROP panel recommended.
- Still PENDING (Priority): MMLU resume 28082599 (est. start 10-15 02:03),
  28082600 (est. 10-15 09:49); MGSM panel 28086605/28086606 (no estimate).
- findings.md: new section "Where do hand-designed scaffolds still help?".

### 2026-10-16 02:05 - batch7 + batch8 inspected; prompt files restored

- WORKING TREE: at 01:41:25 `_mgsm/mgsm_prompt.py`, `_mmlu/mmlu_prompt.py`,
  `_drop/drop_prompt.py` were overwritten (same 0.2 s, not by an agent in this
  log) with near-stock ADAS (~d0acd49): no set_worker_documentation,
  PROMPT_FIELDS or WORKER_MODEL. search.py imports set_worker_documentation, so
  every new job would die at import; maybe_resubmit calls sbatch directly and
  bypasses submit_batch.sh's dirty check. Restored to HEAD 43f5a53 at 01:54 (the
  code the running jobs started from). Overwritten copies + diff kept in
  ~/.copilot/session-state/b051b37d-35d0-4a6e-8863-387617810de7/files/reverted_prompts_0141/.
  Note: submit_batch.sh's dirty check does not cover `_drop/`.
- batch7 MMLU resume COMPLETED (28082599 1,3,5; 28082600 7,8): all 8 designers
  30/30 generations, 37/37 test records, 0 test errors. Selected design vs CoT-SC
  on 800 test: -1.4 to +1.5, every CI includes 0 (largest: nemotron-super gen 25,
  val 66.4 -> test 57.1, +1.5 [-1.2, +4.2]). MMLU null result holds on full runs.
- batch8 MGSM panel (worker qwen3-30b-a3b; 128 val / 800 test). Best seed is LLM
  Debate (val 88.3; test 90.1-91.5 across the 8 per-cell re-evaluations; CoT
  78.4-82.4). Paired bootstrap over test questions, design selected on val only:

  | Designer | gens (att) | best val (gen) | test | vs Debate | vs CoT-SC | val<50% |
  |---|---|---|---|---|---|---|
  | gpt-oss-20b | 30 (31) | 83.6 (2) | 88.2 | -2.1 [-3.9,-0.4] | +0.6 [-1.2,+2.5] | 28/30 |
  | qwen3-14b | 28 (90) exhausted | 86.7 (11) | 87.0 | -4.4 [-6.4,-2.4] | +0.0 [-2.4,+2.4] | 0/28 |
  | qwen3-30b-a3b (self) | 30 (34) | 89.8 (10) | 89.0 | -1.4 [-3.2,+0.5] | +2.2 [+0.2,+4.2] | 0/30 |
  | qwen3.5-27b | 30 (34) | 90.6 (17) | >3600 s | - | - | 0/30 |
  | nemotron-nano | 30 (35) | 44.5 (23) | 44.6 | -46.9 | -42.1 | 30/30 |
  | gpt-oss-120b | 30 (30) | 88.3 (4) | 85.9 | -4.2 [-6.2,-2.2] | -2.1 [-4.4,+0.1] | 8/30 |
  | nemotron-super | 30 (35) | 89.1 (16) | 85.5 | -4.8 [-6.9,-2.8] | -0.4 [-3.0,+2.1] | 2/30 |
  | qwen3.5-35b-a3b | 30 (31) | 87.5 (10, 3-way tie) | 90.2 | +0.1 [-1.4,+1.6] | +2.9 [+1.2,+4.6] | 0/30 |

  - No selected design beats LLM Debate; 4 are significantly worse. Only 5/238
    designs beat Debate even on validation. Picked on TEST (optimistic), the best
    design per cell is at most +0.9 over Debate. qwen3.5-35b's tied designs test
    90.2/88.4/90.5. Two beat CoT-SC (qwen3.5-35b, self-design qwen3-30b).
  - Q6, silent failure: designs where no worker agent reasons before its answer
    field score median 30.5% on val (66/89 below 50%) vs 82.0% (2/149) for
    designs with a reasoning field first. gpt-oss-20b and nemotron-nano almost
    always drop it; gpt-oss-120b mostly survives via worker-written expressions
    evaluated in Python. Not a scorer bug (exact-match scorer, low truncation).
  - Working designs (val >= 50%): Spearman val~test 0.92 (n=142).
  - Cost: qwen3.5-27b's best design uses 54 calls / 75.7k tokens per question
    (Debate 7 / 6.1k): its test run hit the 3600 s sandbox cap and will on retry.
    Next best (gen 8, val 89.1) tests 89.8.
  - qwen3-14b: 42 context overflows at 65,536 (YaRN) -> 28 generations.
- BUG (walltime): 28086605_3 (qwen3.5-27b) TIMEOUT at 20 h. Margin
  ADAS_WALLTIME_MARGIN_SECONDS defaults to 1800 s but one test evaluation can take
  3600 s (sandbox cap), so it started design 25 with 39 min left and was SIGKILLed;
  maybe_resubmit never ran. Search complete (30/30); test has 23 ok + 2 errors of
  37 -> needs a MANUAL resubmit. Margin should exceed the sandbox cap.
- nemotron-super 28086606_6 stopped cleanly 02:02 (search 30/30, test 25 ok + 4
  errors of 37) and resubmitted itself: 28121292_[6] (3 GPU, PENDING). Each
  resume retries test_error designs first; these mostly time out again (<=1 h each).
- NEXT (needs user decision): resubmit qwen3.5-27b test evaluation (ideally after
  raising the margin to > 3600 s); decide whether timed-out designs count as
  failed tests; findings.md MGSM section; CPU analysis.

### 2026-10-17 02:13 - batch10 submitted at commit 07de224

```
e2e_cpu	28200441
mgsm_tests	28200442
```

Inspect with: bash experiments/slurm/status.sh

### 2026-10-17 02:14 - fixes for the MGSM test-evaluation losses; batch10; findings

- (2026-10-16 02:29) Cancelled nemotron-super's self-resubmit 28121292_[6] before it
  started: it asked for 3 GPUs to finish test evaluation only, and would have
  retried its 4 timed-out designs under the same 1 h cap.
- CORRECTION to the 02:05 entry's field-order numbers: that parser missed
  `output_fields=` keyword arguments, so all 30 gpt-oss-120b designs fell into
  the "no reasoning" group by default. The claim that gpt-oss-120b "survives via
  worker-written expressions evaluated in Python" is wrong and withdrawn. Correct
  split (MGSM, 238 designs): 60 have no worker agent with a reasoning field
  before its answer field -> 59 below 50% on validation (median 28.5%); 177
  reasoning-first -> 8 below 50% (median 81.2%); 1 has no answer field.
  Nemotron-Nano 30/30 answer-first, gpt-oss-20b 28/30, gpt-oss-120b 2/30, others
  0. On MMLU, Nemotron-Nano is answer-first in 29/30 but answer-first costs
  little there (other designers' five such designs 50-59%).
- FIXES at 07de224 (e2e 28199300 PASSED, mgsm + drop, 136 checks):
  - Evaluations get at most the time left before the deadline. A cut raises
    DeadlineReached: a search attempt is voided (budget.void_attempt), a test run
    is left unrecorded, and evaluation_summary.json gets stopped_on_deadline.
  - Test cap per design = max(--sandbox_timeout, 2 x its validation wallclock x
    test_size/valid_size), or --test_timeout. test_timeout_s is stored. A
    SandboxTimeout test_error is retried only under a larger cap; for records
    written before this change the cap is parsed from the message (3600 s).
  - maybe_resubmit: also on an evaluation deadline stop; keeps the time limit
    (squeue %l); requests WORKER_TP GPUs once the search is complete.
  - stage2_main.slurm: cells with all generations run evaluation-only
    (ADAS_EVALUATE_ONLY: worker server only, --evaluate_only). In that mode
    preserve_run_logs does not copy budget_summary.json, which stays the
    search's own summary.
  - submit_batch.sh dirty check now covers _drop/.
- batch10 at 07de224: e2e 28200441 -> mgsm_tests 28200442 (panel_mgsm array
  2,3,5,6; 1 GPU, 16 CPU, 36 h; afterok). 32 designs to (re)test:
  qwen3.5-27b 12 missing + 2 timeouts (incl. its selected design, gen 17),
  nemotron-super 8 + 4, qwen3-30b-a3b 4 timeouts, gpt-oss-120b 2 timeouts.
  Caps 1.0-11.3 h. Estimated test time per cell at 2.6-5.2x the validation
  wallclock (observed range): qwen3.5-27b 8-16 h, nemotron-super 10-21 h,
  qwen3-30b 6-12 h, gpt-oss-120b 1.5-3 h. gpt-oss-20b's timeout (validation
  131 s, probably hangs) keeps its 1 h cap and is not retried.
- findings.md: "MMLU panel completed (batch 7)" and "MGSM panel (batch 8)".
  Report tables come from
  ~/.copilot/session-state/b051b37d-35d0-4a6e-8863-387617810de7/files/report_tables.py.
- NEXT: when batch10 finishes, check each task's .out shows "test evaluation
  only, no meta server" and "test evaluation summary" with stopped_on_deadline
  false. Re-run report_tables.py and fill in the rows marked † in findings.md,
  in particular Qwen3.5-27B's selected design (val 90.6, the panel's highest).
- 02:28: batch10 gate e2e 28200441 PASSED at 07de224 (mgsm + drop, 136 checks,
  0 failures). mgsm_tests 28200442 [2,3,5,6] is now eligible (queued, no start
  estimate yet).

### 2026-10-19 - batch10 done; MGSM panel complete

- 28200442 tasks 2,3,5,6 COMPLETED first try (6.7 h, 10.3 h, 2.2 h, 12.8 h),
  all evaluation-only on 1 GPU. evaluation_summary: 37/37 tested, 0 test
  errors, stopped_on_deadline false in all four cells.
- Qwen3.5-27B's selected design (gen 17, val 90.6, 54 calls / 75.7k tokens per
  q) tests 89.4%: -1.5 [-3.1, +0.1] vs LLM Debate, +2.9 [+0.9, +5.0] vs CoT-SC.
- MGSM final: 0/237 designs significantly better than Debate, 200/237
  significantly worse; best-per-cell picked on test +0.9 at most; no design
  cheaper than Debate without being worse. Seed union solves 94.2% of test
  (Debate 90.9%). ADAS paper (GPT-3.5): MGSM 53.4 vs Debate 39.0.
- MMLU: 12/240 designs significantly above CoT-SC on test (~6 expected by
  chance); oracle-on-test up to +4.6; validation selection finds none.
- Panels cost ~390 H100 GPU-hours (MGSM ~310 incl. batch10, MMLU ~85).
- findings.md updated with the final numbers.

### 2026-10-20 - fidelity audit vs stock ADAS (d0acd49)

- Same as stock: 30 gens, 128/800 split + shuffle, 7 seeds, archive with fitness
  shown, 2 reflexion rounds, debug_max 3 (code default; paper says 5), "All 0
  accuracy" rejection, temps 0.8/0.5, worker json_object + 4096 cap.
- Deviations that only help the search: equal-successes budget (stock `n -= 1`
  in a for loop is a no-op, failed gens are lost); score_mgsm accepts numbers
  (stock scored them wrong); crash-tolerant test; _as_text; prompt-field leak fix;
  shared seed cache.
- REAL DEVIATIONS:
  1. Informed meta: worker name + CoT accuracy + nudge ("earn its extra calls",
     "scaffolding ... wasted on a model that already reasons well"). Stock is blind.
  2. Strict designer schema (thought, name, code) - verified with xgrammar
     strict_mode that `reflection` and `debug_thought` are rejected, though the
     stock reflexion/debug prompts ask for them. Designers still reason privately
     (traces in 30/30 designs everywhere except Qwen3-14B 24-25/28-30), but
     reflections are no longer carried into the next turn.
- Unlikely to explain the MGSM null (Debate ~91%, seed union 94.2%). To rule
  out: optional reflection/debug_thought in the schema (stock order) + blind
  meta, ideally on Mistral-7B/MGSM. Awaiting user decision.

### 2026-10-20 15:55 - batch11 submitted at commit 4eb7a11

```
e2e_cpu	28378098
arc_screen	28378099
```

Inspect with: bash experiments/slurm/status.sh

### 2026-10-20 - ARC ported (4eb7a11); batch11 = e2e -> ARC worker screen

- _arc/search.py from the reviewed _mgsm/search.py; ARC parts as stock ADAS:
  worker prompt (FORMAT_INST/CODE_INST), AgentSystem feedback/test-output API,
  exact match on test[0] only (some tasks have 2-3 test inputs; all shown, first
  scored, as stock), fixed splits dataset/sampled_arc_{val,test}_data.pkl
  (20 / 60 tasks), n_repreat 5 on both, 25 generations, 5 seeds (CoT,
  Self-Refine, LLM Debate, CoT-SC, QD). Per-question vectors are questions x
  passes (stock: each task's 5 runs consecutive; order changes no score).
- Stock ARC harness bugs fixed (all verified before fixing):
  exec(code, {}, locals) hid top-level imports/helpers from transform (NameError);
  no time limit on worker code (10 s per transform call now, trace-based, also
  the code's top level); numpy results crashed the example comparison; transforms
  could mutate the shared task grids; AgentSystem stored `test_iuput` but the
  designer is told `test_input`; eval() -> ast.literal_eval; sandbox RLIMIT_AS
  64 GiB. Deviation kept from the other domains: worker output cap 4096 (stock
  ARC 1024).
- answer_kinds histogram per evaluation (resource.answer_kinds,
  test_answer_kinds): correct / wrong_grid / code_error / runtime_error /
  transform_timeout / no_transform / unparseable / ...
- Designer prompt with 5 seeds is ~32k chars (~9k tokens); +~2k tokens per
  design -> ~60k by generation 25. Qwen3-14B (65,536 YaRN, 4096 out) may
  overflow near the end, as on MGSM (28/30).
- ADAS reference (Table 3, test, 60 x 5): GPT-3.5 CoT 6.0, CoT-SC 8.0,
  Self-Refine 6.7, QD 7.0, Debate 4.0; best searched 13.7. Claude-Sonnet:
  Self-Refine 39.3, best transferred 48.3.
- ARC-only e2e 28377511 PASSED (68 checks; stub transforms use a top-level
  import + helper + numpy, which stock exec would have scored 0).
- batch11: e2e 28378098 (mgsm, drop, arc) -> arc_screen 28378099 (array 0-4:
  mistral-7b, phi-4, qwen3-30b-a3b, nemotron-nano, qwen3.5-27b; 1 GPU, 4 h).
- NEXT: inspect the screen (validation accuracy per seed, answer_kinds, CoT vs
  best seed); pick the ARC worker with scaffold headroom; then batch12 =
  s05_cot_arc_<worker> baseline -> 8-designer ARC panel (25 gens, 20/60 x 5).
- 16:17: batch11 gate e2e 28378098 PASSED at 4eb7a11 (mgsm + drop + arc, 204
  checks, 0 failures). arc_screen 28378099 [0-4] eligible, pending on Priority
  (gpu_h100 83/87 nodes allocated).
- 18:00: arc_screen 28378099 still PENDING (Priority) after 1h40m. panel_arc
  stage defaults committed (a04e4ad); panel/baseline cells are added once the
  worker is chosen. Screen summary (accuracy per seed, best-CoT headroom, tasks
  solved by any seed, answer kinds) once it has run:
  python ~/.copilot/session-state/b051b37d-35d0-4a6e-8863-387617810de7/files/arc_screen_summary.py experiments/results
  Choice rule as for MGSM: largest seed gain over CoT, CoT neither ~0 nor near
  ceiling (ADAS GPT-3.5: CoT 6.0, best seed 8.0, search 13.7).

### 2026-10-28 - ARC screen (28378099, 2026-10-21) analysed

- All 5 tasks COMPLETED (8-59 min). Results committed by user (3b6a3a9).
- CoT / best seed (val, 20 tasks x 5): Mistral 0/0, Phi-4 11/20 (Refine),
  Qwen3-30B-A3B 23/42 (CoT-SC), Nemotron-Nano 11/39 (CoT-SC), Qwen3.5-27B 63/80
  (Debate).
- MAIN FINDING: the 4096-token worker cap truncates the reasoning workers'
  JSON (thinking fills it before code): 42% of Qwen3-30B calls, ~45% (+13%
  missing fields) Nemotron, 22% Qwen3.5-27B; Phi-4/Mistral <1%. Most of the
  reasoning workers' scaffold gain is recovered truncations (Qwen3.5-27B:
  +17 correct, -18 no-code, +1 wrong grid).
- Size: neither total nor active params orders the workers; reasoning-trained
  generation does (3.5B-active MoEs > 14.7B dense Phi-4). Capability nested
  (Qwen3.5-27B solves a superset). Written up in findings.md "ARC worker screen".
- NEXT (needs user decision): ARC panel on Phi-4 (clean, ADAS-like), and/or
  re-screen reasoning workers with worker max_tokens 16384 on ARC.

### 2026-10-28 09:22 - batch12 submitted at commit df44cf0

```
e2e_cpu	28650191
arc_screen_r	28650192
```

Inspect with: bash experiments/slurm/status.sh
- (batch12 details) Workers can now reason natively (df44cf0): stage option
  worker_native_reasoning serves the worker with its reasoning parser (qwen3 /
  nemotron_v3); vLLM 0.28 enforces JSON only after </think>
  (enable_in_reasoning=False), so the agent's JSON holds only its fields and the
  trace stays out of every Info. max_tokens 32768 (vLLM clips to context left),
  request_timeout 3600, sandbox_timeout 21600. Seed cache key gets "__native";
  existing caches and cells unchanged (verified offline). reasoning_chars now
  recorded per call. e2e section L; working-tree e2e 28649584 PASSED (216).
  batch12: e2e 28650191 -> arc_screen_r 28650192 [0-2] (qwen3-30b-a3b,
  nemotron-nano, qwen3.5-27b; 1 GPU, 24 h).
- What to check: .out shows the worker launched with "reasoning parser qwen3"
  / "nemotron_v3"; truncated_calls far below the 4k screen; reasoning_chars > 0;
  answer_kinds no_transform mostly gone. Risk: Qwen3-30B at 40,960 context has
  KV room for only ~10 full-length sequences per GPU -> slow; seeds cache as they
  finish, so a timed-out task resumes on resubmit.
- 09:45: batch12 gate 28650191 PASSED (216). 09:46-09:51: all three tasks started;
  workers launched with "reasoning parser qwen3 / nemotron_v3 / qwen3" and passed
  the JSON health probe.
- 10:01 FIRST RESULT (verifies the fix): Qwen3-30B-A3B CoT, native reasoning:
  57% (was 23% JSON-forced at 4k), truncated 0/100 (was 71), no_transform 0
  (was 71), 42 wrong grids, 1 runtime error. ~26k reasoning chars and ~8.8k
  completion tokens per call: the reasoning needs about twice the old 4k cap.
  CoT took 13 min (100 calls); the multi-call seeds will take hours.

### 2026-10-29 - batch12 (native worker reasoning, ARC screen) analysed

- 28650192 tasks 0-2 COMPLETED (3.6 h, 7.6 h, 12.2 h).
- Native CoT / best seed: Nemotron-Nano 65 / 79 (Debate), Qwen3-30B-A3B 57 / 61
  (CoT-SC, CI incl. 0), Qwen3.5-27B 90 / 96 (Debate). Native single-call CoT
  beats the best 4k-JSON scaffold for all three (+26, +15, +10) at under half
  the tokens. Per-task oracle over seeds 85 / 67 / 98.
- Truncation still: Nemotron CoT 13/100 at the 32k budget; Qwen3.5-27B CoT-SC
  108/600 (final-decision prompt with 5 prior solutions leaves less context).
- findings.md: new section; batch-11 reasoning-worker rows superseded.
- No ARC search run yet. Candidates for one: Phi-4 (ADAS-like room, cheap) and
  Qwen3-30B-A3B native (does search beat a reasoning model's own CoT?).

### 2026-10-29 01:29 - batch13 submitted at commit c1af459

```
arc_baseline	28689966
designers_1gpu	28689967
designers_2gpu	28689968
```

Inspect with: bash experiments/slurm/status.sh

### 2026-10-29 - batch13: ARC designer panel, Phi-4 worker

- User: run only the Phi-4 ARC search. Commit c1af459: stage panel_arc (25 gens,
  20/60 tasks x 5 runs, 75 attempts), cells par_qwen3.5-27b_a (idx 0, 2 GPU),
  par_gpt-oss-120b_a (1, 3 GPU), par_qwen3.5-35b-a3b_a (2, 3 GPU); baseline
  cell s05_cot_arc_phi-4 (stage 0.5 idx 10). ARC --baseline path checked
  offline against the e2e stub (exact ground truth). No code change since the
  df44cf0 e2e (216 checks), so no e2e gate.
- 28689966 baseline COMPLETED 01:32: Phi-4 ARC CoT 9.0% [4.0, 15.0] (screen
  11%). Designers 28689967 [0] + 28689968 [1-2] released, PENDING (Priority)
  at 02:27.
- What to check when they run: .out shows "Initial Archive (cached)" x5, then
  generation 1; designer prompt starts ~9k tokens (5 ARC seeds), grows per
  design. Phi-4's 16k context (like GPT-3.5's) may overflow on agents that
  pass many solutions to a final agent -> "context is too long" goes to the
  debug loop, as in stock ADAS.
- Compare against: CoT 9-11%, best seed Self-Refine 20%, per-task seed oracle
  28% (validation). ADAS/GPT-3.5 test: 6.0 / 8.0 -> 13.7 searched.

### 2026-10-29 12:40 - batch13 partial results (ARC panel, Phi-4)

- 28689968_1 gpt-oss-120b COMPLETED 05:01-08:36 (25 gens in 31 attempts, 30/30
  tested). 28689967_0 qwen3.5-27b RUNNING since 05:59: search 25/25 in 28
  attempts, test 19/30. 28689968_2 qwen3.5-35b PENDING (Priority).
- Selected designs on test: gpt-oss-120b gen 18 31.3%, qwen3.5-27b gen 10 30.3%;
  pooled seeds 17.2-22.0%. Qwen3.5-27B +8.3 [+3.7, +13.5] vs the best seed on
  test (QD) -> first clear ADAS gain in the project.
- gpt-oss-120b's gens 17-22 contain a hand-coded DSL program search that answers
  7/60 test tasks correctly without any worker call (checked by running the code
  with a stubbed worker); its worker fallback scores like the seeds.
- Direct-answer design (gpt-oss gen 1, no code, 1 call): 25.0% test, above all
  code-writing seeds (n.s.).
- Seed re-evaluation differs across cells (Self-Refine 22.3 vs 16.3, CI excl. 0)
  -> compare against seeds pooled over cells.
- findings.md: "ARC designer panel, Phi-4 worker" (partial).

### 2026-10-30 - batch13 complete (ARC panel, Phi-4)

- 28689967_0 qwen3.5-27b COMPLETED (7.9 h; 29/30 tested, 1 timeout);
  28689968_2 qwen3.5-35b-a3b COMPLETED 2026-10-30 14:55 (15.2 h, 25 gens in 27
  attempts, 30/30 tested).
- Selected designs on test vs best pooled seed (QD 20.9%, 15 runs/task):
  qwen3.5-35b-a3b gen 17 36.0% +15.1 [+9.4, +21.1] (45 calls/task, no
  worker-free answers); gpt-oss-120b 31.3% +10.4 [-0.4, +21.4]; qwen3.5-27b
  30.3% +9.4 [+4.8, +14.6]. findings.md ARC section updated to final.

### 2026-10-30 - DROP panel prepared for another session; DROP baseline bug fixed

- BUG FIXED: _drop/search.py run_baseline printed s['correct'], but DROP samples
  carry 'f1' -> KeyError after the first pass of any DROP CoT baseline (never
  run before). e2e section M now runs --baseline cot in all three domains;
  28777636 PASSED (222 checks).
- Prompt for the DROP designer panel (Mistral-7B worker; Qwen3.5-27B,
  gpt-oss-120b, Qwen3.5-35B-A3B designers; ADAS DROP protocol 30 gens, 128/800,
  1 pass; cells pdr_*; baseline s05_cot_drop_mistral-7b at stage 0.5 idx 11;
  batch14) saved at
  ~/.copilot/session-state/b051b37d-35d0-4a6e-8863-387617810de7/files/drop_panel_prompt.md

### 2026-10-30 17:37 - batch14 submitted at commit 33df850

```
drop_baseline	28779455
designers_1gpu	28779456
designers_2gpu	28779457
```

Inspect with: bash experiments/slurm/status.sh

### 2026-10-30 - batch14: DROP designer panel, Mistral-7B worker

- Commit 33df850 (config only): stage panel_drop (ADAS DROP protocol: 30 gens,
  128 val / 800 test, 1 pass, 90 attempts, debug 3, require_seed_cache); cells
  pdr_qwen3.5-27b_a (idx 0, 2 GPU), pdr_gpt-oss-120b_a (1, 3 GPU),
  pdr_qwen3.5-35b-a3b_a (2, 3 GPU), worker mistral-7b; baseline cell
  s05_cot_drop_mistral-7b (stage 0.5 idx 11, 128 x 5). No code change since
  the b2ca802 e2e (28777636, 222 checks), so no e2e gate.
- Seed archive reused from the batch-9 screen
  (mistralai_Mistral-7B-Instruct-v0.2__drop__valid128__shuffle0__rep1__None.json,
  7 seeds, 2026-10-14). DROP code changed since only in deadline/test-cap
  handling, instrumentation and the baseline print, not in scoring, so it is
  still valid.
- Dry run (session script dryrun_batch14.sh, throwaway results root): each new
  cell resolved and parsed by _drop/search.py build_parser. Domain drop,
  128/800, rep 1, 30 gens / 90 attempts, --require_seed_cache, seed-cache name
  equals the cached file and its 7 seed names equal get_init_archive(); meta
  Qwen3.5-27B tp1, gpt-oss-120b tp2, Qwen3.5-35B-A3B tp2; informed with
  --worker_cot_accuracy. Without the DROP baseline the designers refuse; an
  MGSM baseline file is refused for DROP. Existing stage indices unchanged.
- scontrol: 28779456 and 28779457 Dependency=afterok:28779455_*; ReqTRES gpu
  1 / 2 / 3, cpu 16 / 32 / 48.
- What to check: baseline F1 vs screen CoT 44.6 (1 pass) and cot_baseline.json
  domain drop; each designer .out shows "Initial Archive (cached)" x7 then
  Generation 1. Expect "context is too long" debug rounds (Mistral 32k).
- Compare against (screen, val F1): CoT 44.6, CoT-SC 46.7, Self-Refine 42.8,
  Debate 49.9 (best), Step-back 25.1, QD 39.2, Role Assignment 45.9. ADAS with
  GPT-3.5: CoT 64.2, best seed 65.8, searched 79.4 (+13.6).
- 2026-10-31 10:40: 28779455 (baseline) still PENDING (Priority) after 17 h;
  gpu_h100 83/84 nodes allocated; SLURM estimated start 2026-10-31 16:11.
  Designers PENDING (Dependency). Shortening the baseline's 4 h limit (past
  baselines ran 2-5 min) to help backfill is not allowed for users
  (scontrol update: Access/permission denied); not resubmitted, to keep its
  accrued age priority and the afterok chain.
- 2026-10-31 10:42-10:44: 28779455_11 baseline COMPLETED (backfilled, 2.5 min,
  gcn128). Mistral-7B DROP CoT F1 42.3% [38.9, 45.8] (128 x 5 = 640 calls;
  per pass 40.1 / 42.6 / 45.4 / 43.1 / 40.5); screen 44.6 (1 pass) is inside
  that spread. 20/640 empty answers, 0 failed calls. cot_baseline.json domain
  drop, accuracy 0.4234: the informed designers are told 42.3%. Designers
  28779456 [0] and 28779457 [1-2] released from the dependency, PENDING.
- 2026-10-31 16:53: designers 28779456 [0] and 28779457 [1-2] PENDING
  (Priority); no designer output yet. SLURM's estimated start is 2026-11-02
  15:20-15:50 (gpu_h100 83/84 nodes allocated).
- 2026-11-01 00:05: designers 28779456 [0] and 28779457 [1-2] still PENDING
  (Priority) 13 h after release; gpu_h100 full. SLURM's estimated start has
  drifted between 2026-11-01 02:37 and 2026-11-02 18:00; latest ~11:00 Nov 1.
- 2026-11-01 06:19: 28779457_1 pdr_gpt-oss-120b_a STARTED (gcn129; worker
  port 8598 GPU 0, meta tp=2 port 8599 GPUs 1-2). .out: "Initial Archive
  (cached)" x7, then Generation 1 (attempt 1/90) at ~06:33; gen 1 F1 39.0%
  [31.6, 46.5], 3 empty answers, 0 failed calls of 128.
  28779456_0 (qwen3.5-27b) and 28779457_2 (qwen3.5-35b-a3b) still PENDING.
- Health-probe note: this job printed guided_json=False for worker and meta
  (ARC panel: True). That probe asks for a whole design JSON at temperature 0
  in 4,096 tokens and configures nothing: worker calls use json_object (no
  schema), and the designer's schema calls only fall back on a server
  BadRequest. No errors in _serving_logs/{worker_8598,meta_8599}.log; gen 1's
  design parsed. Past logs: worker probe False in 37, True in 38 jobs.
- 2026-11-01 07:02: 28779456_0 pdr_qwen3.5-27b_a STARTED (gcn124; meta tp=1,
  reasoning parser qwen3). 10:05: 28779457_2 pdr_qwen3.5-35b-a3b_a STARTED
  (gcn89; meta tp=2). Both .out: "Initial Archive (cached)" x7 (0 uncached),
  then Generation 1; health probes guided_json=True. No context-overflow
  messages so far in any cell.
- 2026-11-01 10:25 snapshot (interim, validation only, n=128, 1 pass; Debate
  49.9 is the best seed): DROP search is fast.
  - gpt-oss-120b: search done, 30 gens in 30 attempts; best val 47.8 (gen 27,
    "Self-Consistent Ranker"), none above Debate; 11/30 below 30 F1; test 22/37.
  - Qwen3.5-27B: search done, 30 gens in 32 attempts; best val 53.2 (gen 28,
    "Adaptive Type-Aware Debate"), 3 above Debate; 9/30 below 30; test 1/37.
  - Qwen3.5-35B-A3B: generation 2.
- NEXT (follow-up session): partial findings when the first cell completes,
  final when all three do (plan: validation-only selection + ties; seeds
  pooled over the 3 cells; paired bootstrap on per-question F1 vs pooled
  Debate, best pooled seed on test, CoT; upper bound; worker-free stub check;
  answer-before-reasoning; cost). Reusable scripts:
  ~/.copilot/session-state/b051b37d-35d0-4a6e-8863-387617810de7/files/
  {panel_summary.py, report_tables.py}; this session's plan and dry run:
  ~/.copilot/session-state/dbfc01f3-fe65-4ebd-9662-20f07f93008e/{plan.md, files/}.
- 2026-11-01: designers started. 28779457_1 gpt-oss-120b 06:19 (gcn129),
  28779456_0 qwen3.5-27b 07:02 (gcn124), 28779457_2 qwen3.5-35b-a3b 10:05
  (gcn89). Each .out: correct worker/meta and TP, "Initial Archive (cached)"
  x7, uncached 0, then "Generation 1 (attempt 1/90)". No "context is too
  long" so far.
- gpt-oss-120b cell's probe printed guided_json=False for both servers (True
  in the other cells). Harmless: worker calls send no schema (json_object
  mode, as stock ADAS), and the meta server answered all 98 requests 200 (the
  json_schema fallback needs a 400) and ran the grammar-bitmask kernel. Likely
  the probe's 4,096-token budget spent on gpt-oss reasoning. The same probe
  read False on pan_gpt-oss-120b_a's worker before.
- 10:25 snapshot (validation F1, 128 q): qwen3.5-27b 30 gens in 32 attempts
  (2 json_parse_error), best gen 28 "Adaptive Type-Aware Debate" 53.2
  [45.4, 61.0], 7 calls/q; 3/30 above Debate's 49.9, 9/30 below 30, median
  39.8. gpt-oss-120b 30 gens in 30 attempts, best gen 27 "Self-Consistent
  Ranker" 47.8, 24 calls/q; 0/30 above Debate, 11/30 below 30; its designs are
  mostly extract -> code/expression -> verify. Both in test evaluation
  (gpt-oss 21/37 tested). Seeds re-scored on test in the gpt-oss cell: CoT
  39.0, CoT-SC 42.6, Refine 37.1, Debate 40.5, Step-back 29.0, QD 39.4,
  Roles 39.8 (Debate's 49.9 on validation was partly selection luck). Best
  tested design so far: gen 9 "Extract-Generate-Code-Verify" 47.1 (val 46.8).
  Code-executing designs: run the worker-free check before crediting them.
- worker calls log JSON errors in all cells ("not returning enough fields"
  13-20%, as in the seed screen): Mistral output, not a server difference.

### 2026-11-02 - batch14 complete (DROP panel, Mistral-7B worker): headline

- All three COMPLETED 2026-11-01, no resubmissions: gpt-oss-120b 06:19-12:43
  (6.4 h), qwen3.5-27b 07:02-13:58 (6.9 h), qwen3.5-35b-a3b 10:06-14:33
  (4.5 h). 30 gens each (30 / 32 / 30 attempts); 37/37 designs tested in
  every cell, 0 test errors.
- Seeds re-scored on the 800 test questions, per cell / pooled: CoT
  41.1/39.0/39.8 -> 40.0, CoT-SC 43.4 (best pooled), Self-Refine 38.5,
  Debate 40.5 (best on val, 49.9), Step-back 28.5, QD 38.8, Roles 40.6.
  Every agent scores ~5 F1 lower on test than on validation. Seed oracle
  (max F1 over the 21 seed runs) 79.4.
- Validation-selected designs (no ties), test F1 and paired bootstrap over
  the 800 questions vs pooled seeds (95% CI):
  - qwen3.5-27b gen 28 "Adaptive Type-Aware Debate": val 53.2, test 46.1;
    vs Debate +5.6 [+2.6, +8.5], vs CoT-SC +2.7 [-0.2, +5.8], vs CoT +6.1
    [+3.1, +9.2]; 7 calls / 8.5k tokens per question (Debate 7 / 6.8k).
  - gpt-oss-120b gen 27 "Self-Consistent Ranker": val 47.8, test 40.2;
    vs Debate -0.3, vs CoT-SC -3.2 [-6.3, +0.1], vs CoT +0.3; 25 calls /
    24.5k tokens.
  - qwen3.5-35b-a3b gen 8 "Confidence-Gated Debate": val 47.8, test 41.4;
    vs Debate +0.9, vs CoT-SC -2.0, vs CoT +1.4; 3 calls / 3.2k tokens.
    18/30 of its designs score below 30 F1 on validation.
- Upper bound (best design by test) vs pooled CoT-SC: qwen3.5-27b gen 29
  46.6 (+3.2 [+0.2, +6.2]), gpt-oss-120b gen 9 47.1 (+3.6 [+0.2, +7.1]);
  1/30 significantly above CoT-SC in each; none for qwen3.5-35b-a3b.
  Spearman val~test 0.94 / 0.94 / 0.86.
- Reading so far: at most a small gain (+3 F1 over the best seed on test,
  CI touching 0), nothing like ADAS's +13.6 on DROP or this project's ARC
  result. Script: session dbfc01f3 files/drop_headline.py.
- Still to do before findings.md: worker-free check (gpt-oss-120b's gen 9 is
  extract -> code -> verify), answer-before-reasoning split, full table.

### 2026-10-28/29 - Copilot SDK arm (local machine, not Snellius)

Written on the Copilot branch and merged on 2026-11-02 (33a9443); results and
tables in findings_copilot.md.

- 2026-10-28: Copilot SDK arm added (local machine, not Snellius). Plan:
  experimental_plan_copilot.md. Gateway experiments/serving/copilot_gateway.py,
  runner experiments/local/run_cell.py, probes experiments/serving/copilot_probe.py,
  grid experiments/config/copilot_cells.yaml. Shared changes: resources carry
  credits/credits_per_question; --test_top_k lean protocol; the sandbox may reach
  only the worker endpoint; GPQA ported to the instrumented pipeline. Offline
  tests passed (search_e2e mgsm/drop/gpqa, copilot_gateway_test, copilot_e2e).
  NEXT: Copilot login, then Phase 0 (inventory, audit gate, capabilities,
  throughput, cp0_smoke). No credits spent yet.
- 2026-10-29: Copilot arm Phases 0 and 1 done (local Mac; details and tables in
  findings_copilot.md). Login works only in the SDK's copilot-cli client mode (now the
  default). Audit gate passed (claude-haiku-5.5, gpt-6-luna, gpt-5.6-luna: one call per
  request, <= 54 billed tokens for a minimal prompt, reported cost == price table).
  gpt-5.4-nano not offered -> gpt-5.6-luna. Fixes: Haiku answer parsing (Python-dict
  and unescaped-apostrophe replies; Haiku cells rerun, first run kept as
  _superseded_v1_*), bare JSON number crash (RoleClient), DROP run_baseline KeyError,
  call pacing 200/min, caffeinate -s (the Mac idle-slept under -i).
  Screen: 0/6 seeds at CoT+5 on all 12 worker x domain pairs; mean seed-CoT -0.1.
  Pick (pre-registered): DROP + claude-haiku-5.5; cp1_baseline_cot 74.7% F1.
  Spend 2,289 credits. NEXT: decide Phase 2 protocol (gate says lean) and scope.
- 2026-10-29 (later): Copilot arm Phases 2 and 3 done, Phase 4 layers run
  (findings_copilot.md). Lean protocol (test_top_k 5, 300 test questions).
  cp2 a/b: selected designs 95.1/93.4% test, +14.7/+12.8 vs SC; format-CoT (CoT plus a
  minimal-answer instruction, one call) 94.8%, so the gain is answer format. cp3_random:
  0/40 designs above the best seed, selected -1.8 vs SC. cp3_plain: GPT-6.1 Sol and Sonnet
  5.5 add +1.6/-0.8 over Haiku format-CoT at 8x/23x cost; Opus 5.5 rejects the ADAS
  worker prompt (cell disabled). cp3_effortcontrast: high-low within +/-0.5 for CoT,
  format-CoT, design a. cp3_effort searches: low 90.8% (-3.6 vs format-CoT), high 94.8%
  (0.0). cp3_transfer: design a is -10/-7 vs format-CoT on gpt-6-luna/gpt-5.6-luna.
  Fixes and ops: rate_limit_backoff (Sonnet rate-limited calls are billed: 339 credits),
  max_retry_wait 3000 s (lid-close outages, no failed calls), run_cell
  --max_calls_per_minute; stop a cell with SIGINT, not SIGTERM. Spend 8,724 credits total.
  Nothing committed. NEXT (optional): more designers from the reserve, the hybrid arm.
- 2026-10-30: GPT-6 Luna replication (pre-registered in experimental_plan_copilot.md),
  findings in findings_copilot_luna.md. New: shared account pace across gateways
  (SharedPacer, pace_rates {all: 550}; the rate limit is per account), tagged designer
  sessions, thread-local instrumentation, _drop/search.py --proposals_per_round (batch
  rounds), run_parallel.py (after: deps, .cell_done.json), replication_report.py;
  run_cell.py treats SIGTERM like SIGINT. Offline suites green. 20 cells in 7.7 h,
  241k calls, 1,019 rate-limit errors (not billed), 0 failed worker calls; 3,824 credits
  + 66 gate; campaign total 12,613. Results: 8/8 searches beat SC (+5.9 to +25.4), 0/8 beat
  format-CoT 94.0% (best -0.2/-0.7); Haiku-for-Luna 90-94% in 3/4, Luna-for-Luna 75-81%
  (rarely writes the format instruction); batch K=3 no detectable loss, 2-3x faster;
  random 0/40 above best seed. Nothing committed.
- 2026-11-24: designer x worker crossover (experimental_plan_copilot_crossover.md), on
  branch designer-crossover in worktree ../ADAS-crossover (main merged with
  copilot-experiments; results root symlinked to ADAS/experiments/results_copilot).
  New: experiments/local/crossover_splits.py (DROP-hard pool, reference, audit, build;
  ARC-hard v1 and relabelled v2), DROP --seed_cache_tag and split files used whole,
  run_cell data paths and baseline_cell_prefix, gateway fails content-filtered empty
  replies (HTTP 422, ledger error, counter). Offline suites green.
  Wave 1 (03:46): DROP pool reference done (GPT-5.6 Luna format-CoT x2 on 7,772 unused
  questions: mean F1 92.75%, 377 below 0.5, 1,124 below 1.0). Void: Copilot's content
  filter withheld Claude worker replies (Haiku 100% of code calls on ARC-hard v1, 78% on
  stock DROP; Sonnet calls hung), scored as empty answers; cells moved to _void_v1_*.
  Sonnet as ARC worker dropped (6.6 credits/call). Spend 8,016 credits of 200,000
  (campaign 21,553). BLOCKED: Copilot login expired ~14:18 ("Not authenticated").
  NEXT after `copilot` /login: re-probe the filter (plan Amendment 1), then
  `crossover_splits.py drop-audit` and `drop-build`, set seed_cache_tag in cpx_drophard,
  then groups xover_screen, xover_search + xover_controls.
- 2026-11-24/25: crossover running (plan Amendments 2 and 3). Copilot withholds every
  Claude Haiku 5.5 reply that asks for JSON (worker unusable; designer fine), so GPT-6 Luna
  is the weaker worker; Sonnet worker on DROP only. DROP-hard v1 built (GPT-6.1 Sol audit
  at mean F1 < 1.0: 807 of 1,124 kept; 428 sampled, tag drophard-134db743-v1). Screen:
  DROP-hard Luna CoT 56.9%, best fixed 68.8% (format-CoT); Sonnet CoT 68.7%, best 74.5%;
  ARC-hard v2 Luna CoT 65.0%, best 83.3% (Self-Refine): all unsaturated. Gateway: filtered
  replies (placeholder text, 0 output tokens) fail with 422; pacer also spends from `all`
  with weights (Sonnet 3), rates all=340, claude-sonnet-5.5=110. seed_share.py copies each
  worker's seed test results into searches not yet testing. 2026-11-25 ~14:00-17:30: an
  outage (transient errors), then "400 model is not supported" halted the Sonnet cells;
  run_sonnet_resume.sh (in _xover_logs) resumes them. Drivers: drop_luna_search.log,
  arc_luna_search.log, sonnet_resume.log, seed_share.log under results_copilot/_xover_logs.
  Report: experiments/local/crossover_report.py report.
- 2026-11-26: crossover complete. The last ARC-hard searches ended at 16:51; the
  worker-disabled attribution cell (cpx_aattrib_archard_gpt-6-luna, 0 credits) scored 0 of
  142 for all six selected designs. ARC-hard v2 test (control 71.8%): Sonnet for Luna
  90.8/86.6%, Haiku for Luna 83.8/84.5%, Luna for Luna 92.3/83.1%, random 81.7%; Sonnet
  minus Haiku +4.6 [+0.7, +8.8], Sonnet minus Luna +1.1 [-2.1, +4.2]. DROP-hard unchanged
  (2x2 designer +3.3, worker +8.2, interaction +4.7). Study ledgers: 93,424 credits
  (85,490 reported cells, 7,621 void, 313 probes/audit), campaign 106,961. Findings:
  findings_copilot_crossover.md; report and screen under
  results_copilot/_analysis/crossover/.
- 2026-11-27: designer-crossover merged into main (1f568a9). One conflict:
  findings_copilot_luna.md was added on both sides; kept main's 2026-11-24 rewrite. Offline
  suites green on the merge (copilot_gateway_test, copilot_e2e, search_e2e drop and arc).
  README, findings_copilot.md and study_assessment_2026-11-26.md now point to the crossover
  findings. The ../ADAS-crossover worktree is no longer needed.

### 2026-11-09 - merge 33a9443 left conflict markers; fixed. batch15 prepared (reviewer controls)

- BUG FIXED: the merge of the Copilot and Snellius branches (33a9443) committed
  conflict markers in 6 files. instrumentation.py and model_router.py are imported
  by every search, so any job at 33a9443 would have died in the import preflight
  (SyntaxError); _drop/search.py and search_e2e.py too. Resolved keeping both
  sides: add_usage takes credits (Copilot) and reasoning_chars (native reasoning);
  e2e keeps all sections, guarded by what each domain implements: L lean protocol
  (not ARC: no --test_top_k), M batch rounds (DROP), N native worker (not GPQA),
  O CoT baseline. The Copilot RUNLOG bullets moved to their own section above.
- batch15 answers a mock TMLR review. Three controls, all at one commit:
  - A (DROP, Mistral-7B; controls:0 + CPU): is the DROP panel's gain answer
    format? CoT, format-CoT (the Copilot arm's control, byte-identical code) and
    Qwen3.5-27B's selected design (gen 28, val 53.2, panel test 46.1) re-run in one
    cell on the 800 test questions, so they compare paired. Plus the worker-free
    check (new experiments/analysis/worker_free_check.py): every pdr_* design re-run
    through the production test path against a stub worker that answers every field
    with "" -- what still scores, the design's own code answered. Smoke on
    pdr_gpt-oss-120b_a (6 questions): 37/37 ran, seeds 0, as they must be.
  - B (MGSM, Qwen3-30B-A3B): does reasoning natively close the JSON-forced worker's
    CoT 78.8% -> Debate 90-91% gap, as on ARC (batch 12)? The 7 seeds on 128
    validation + 800 test questions (controls:1, new condition seed_test: no search,
    n_generation 0) and CoT at 128 x 5 (controls:2), served with the qwen3
    reasoning parser, 32k output, as arc_screen_r. JSON-mode seeds need 24 calls
    and 18k tokens per question, so 24 h for controls:1.
  - C (MGSM): pmg_qwen3.5-35b-a3b_a (informed: best MGSM selection, 90.2%, +0.1 vs
    Debate) re-run with both deviations of the 2026-10-20 fidelity audit undone:
    blind designer (no worker name, accuracy or "earn its extra calls") and
    designer replies in json_object mode as stock ADAS (new --stock_meta_format,
    MGSM only), so reflexion/debug turns can carry `reflection`/`debug_thought`.
    Same worker (JSON-forced), seed archive, 30 gens / 90 attempts, 128/800.
    Informed run: 11.8 h on 3 GPUs.
- New: conditions seed_test and test_archive (prepare_test_archive from
  experiments/local/run_cell.py, so a control's archive is built identically in
  both arms); stage "controls"; experiments/analysis/controls_report.py (tables;
  reproduces the published Qwen3.5-35B-A3B MGSM row and answer-first split);
  e2e sections Q (seed_test), R (test_archive) and P (stock format: json_object
  only, reflection carried in the conversation and stripped from the archive,
  blind prompt; default runs keep the strict schema). submit_batch.sh's commit
  check now covers experiments/local.
- Dry run (session dryrun_batch15.sh, throwaway results root): existing stage
  indices unchanged (0.5:9/11, panel_mgsm:0/7, panel_drop:2, panel_arc:2); the
  four new selectors resolve and parse with each domain's build_parser; native
  cells use the qwen3 worker parser and a new __native seed cache; the stock cell
  gets --blind_meta --stock_meta_format, the shared MGSM seed archive and meta TP
  2; the Check A archive is gen 28 + CoT + format-CoT.
- What to compare against: A: CoT 40.0 / CoT-SC 43.4 / Debate 40.5 pooled over
  the 3 DROP cells, selected design 46.1. B: JSON CoT 78.8% (128 x 5), JSON seeds
  pooled over the 8 MGSM cells on test (Debate 90.6%, SC 87.0%). C: informed row
  30 (31), val 87.5% (g10, 3-way tie), test 90.2%, +0.1 [-1.4, +1.6] vs Debate.
- Working-tree e2e 29040125 PASSED (mgsm, drop, arc; new sections P, Q, R; 30
  min). A second e2e, 29040231 (submitted from a terminal at 20:27, after
  07_e2e_cpu.slurm gained a gpqa run and a 1.5 h limit), PASSED all four domains
  in 40 min; that change is committed with batch15, so the gate now covers GPQA.
- 6a63a42 also swept in edits made outside this session at 20:26-20:27 (the
  07_e2e_cpu.slurm gpqa run and 1.5 h limit, worker_free.slurm 12 h, and a second,
  equivalent `batch15)` block in submit_batch.sh). Bash runs the first match, so the
  second block was dead code: removed, keeping its stricter input check (all 37
  test records of every DROP cell). batch15.tsv guards against a second submission.

### 2026-11-09 21:10 - batch15 submitted at commit 37a4e0d

```
e2e_cpu	29041139
controls	29041149
native_seeds	29041160
worker_free	29041161
stock_designer	29041162
```

Inspect with: bash experiments/slurm/status.sh

### 2026-11-09 - batch15: e2e gate passed; worker-free check done (Check A2)

- 29041139 e2e at 37a4e0d PASSED (mgsm, drop, arc, gpqa; 40 min). GPU jobs
  released; at 21:52 all PENDING (Priority), gpu_h100 81/88 nodes allocated.
- 29041161 worker_free COMPLETED (genoa, 39 min, 0 failed runs). Every design of
  the three DROP panel cells re-run on the 800 test questions with a stub worker
  that answers every field with "": 0 of 90 designs score anything, and 0 of 21
  seed runs (as they must). 683k stub calls. So on DROP every point the searched
  designs earn comes through Mistral-7B; the code-executing designs (gpt-oss-120b's
  extract -> code -> verify, incl. its upper-bound gen 9) only post-process worker
  output. Unlike ARC, where gpt-oss-120b's hand-coded DSL answered 7/60 tasks alone.
  Reports: experiments/results/_worker_free/<cell>/worker_free_report.json.
- 23:45: GPU jobs still PENDING (Priority), gpu_h100 81/88. Shortening the
  controls' 4 h limit is denied for users (scontrol update), so 29041149 [0,2]
  (format-CoT DROP, native CoT 128 x 5; minutes of compute each) was cancelled
  before starting and resubmitted with --time=01:30:00 to backfill: 29045835
  [0,2] (batch15.tsv controls_r). Code unchanged since 37a4e0d.
- 2026-11-10 04:20: all three GPU jobs still PENDING (Priority) after 6.5 h;
  SLURM's estimate for the 20-24 h jobs is 2026-11-13 ~21:00, and sbatch
  --test-only gives similar or later starts on gpu_a100, so nothing was moved.
- NEXT (follow-up session), as each job finishes:
  - 29045835_0 ctl_formatcot_drop_mistral-7b: .out shows "test archive: ..." and
    3 designs tested (selected gen 28, CoT, format-CoT); evaluation_summary 3/3.
    Check the CoT re-run lands in the panel's 39.0-41.1 range (noise check).
  - 29045835_2 ctl_native_cot_qwen3-30b-a3b: worker launched with "reasoning
    parser qwen3"; cot_baseline.json worker_native_reasoning true; truncated calls
    near 0 (JSON-forced: 6/128 per pass).
  - 29041160_1 ctl_native_seeds_qwen3-30b-a3b: 7 seeds "Initial Archive" (not
    cached; new __native cache), "search budget summary" with 0 successes, then
    7 test runs; evaluation_summary 7/7. No designer server is launched.
  - 29041162_8 pmg_qwen3.5-35b-a3b_stock: .out prints "designer replies:
    json_object"; "Initial Archive (cached)" x7; 30 gens (resubmits itself at the
    20 h deadline if needed); 37/37 tested. Failure histogram vs informed twin
    (1 failure in 31 attempts): json_object mode may add json/key errors.
  - Tables: python -m experiments.analysis.controls_report (sections A, B, C;
    each prints "no results yet" until its cell exists). Then findings.md:
    a new "# Reviewer controls - batch 15" section at the end (build_site.py reads
    the "# MGSM panel" / "# MMLU panel completed" tables by heading and 8-row
    order; do not add rows there).

### 2026-11-11 - correction; no Copilot work on Snellius

- CORRECTION to two 2026-11-09 bullets: there were no edits "outside this session"
  and no second agent. The e2e job 29040231, the gpqa run and 1.5 h limit in
  07_e2e_cpu.slurm, worker_free.slurm's 12 h limit, and the duplicate `batch15)`
  block (removed in 37a4e0d) were all made by the same session that wrote batch15,
  which then misattributed them. Commits 4c03f76-1dc6c17 are that session's.
- User instruction: run nothing that needs GitHub Copilot agents on this machine.
  Checked 02:05: no Copilot-arm process (run_cell.py, run_parallel.py,
  copilot_gateway, copilot_probe), no such SLURM job, no
  experiments/results_copilot here; nothing to cancel. The 3 pending batch15 GPU
  jobs are vLLM-only. 29045835_0 imports prepare_test_archive from
  experiments/local/run_cell.py: a pure function that writes the archive JSON (no
  gateway, no model call). The offline copilot_gateway_test.py / copilot_e2e.py
  (fake backend, no SDK, no credits) were run here on 2026-11-09 and will not be
  run here again. The Copilot arm stays on the local Mac.
