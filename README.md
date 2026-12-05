# Cost and Code Integrity in Code Editing with Small Open Models: replication package

Code, data and logs for a study of whole-file rewriting versus search/replace editing with small open code models used
without fine-tuning, on CanItEdit and on a padded-file extension of it. The package lets you:

* re-run every analysis of the paper from the archived logs, on a laptop, without a GPU;
* rebuild the padded-file extension and check it;
* re-run the generations on Kaggle (2 x NVIDIA T4) with the same code and prompts.

The paper calls the files of this extension *padded files*: each CanItEdit task is padded with unrelated code taken
from other tasks. File, directory and script names keep the prefix `long`.

Authors: Khalida Guesmia and Nadira Benmedakhene, Department of Computer Science, Faculty of Sciences, Benyoucef
Benkhedda University of Algiers 1, Algeria.

## Contents

```
src/
  editfmt.py        evaluation protocol: data, frozen prompts, verifier, matcher, test runner, generation loop,
                    offline strategy replay and statistics
  longfiles.py      padded-file problems, frozen exploration/confirmation split, integrity check, robust backend
  refactorfiles.py  real-file check on Aider's refactoring benchmark: data, refactoring check, integrity check
  adaptedprompt.py  adapted prompt for DeepSeek-Coder (sensitivity run, variant adapted-a1)
scripts/
  build_long.py     builds data/canitedit_long.jsonl (level 500: canitedit_long_L500.jsonl) from CanItEdit
  check_long.py     checks the padded-file extension (parsing, reference blocks, integrity, tests)
  build_refactor.py builds data/aider_refactor.jsonl from Aider's refactoring benchmark
  build_notebooks.py  builds the Kaggle notebooks from src/
  run_analyses.sh   runs every analysis and writes the outputs to outputs/
notebooks/
  short_files.ipynb   generation on CanItEdit (short files)
  long_files.ipynb    generation on the padded-file extension
  real_files.ipynb    generation on the real files (Aider's refactoring benchmark)
  screen_models.ipynb feasibility screening of candidate model families (interactive session)
  attention_check.ipynb  same outputs with and without the attention fix (Qwen2.5-Coder-14B, one prompt at a time)
data/
  canitedit/test-00000-of-00001.parquet   CanItEdit test split (105 tasks)
  canitedit_long.jsonl                    padded-file extension, about 1,000 and 2,000 tokens (100 tasks x 2 lengths)
  canitedit_long_L500.jsonl               padded-file extension, about 500 tokens
  aider_refactor.jsonl                    real files: 28 tasks of Aider's refactoring benchmark
  split.json                              frozen exploration/confirmation split of the tasks
results/
  short/<model>/    short_<model>_{whole,sr}.jsonl, short_<model>_config.json, features.csv
  long/<model>_L<level>_<half>/   long_<run>_{whole,sr}.jsonl, long_<run>_config.json, features_long.csv
  real/<model>-<precision>/       runs on the real files
  attention_check/                outputs with and without the attention fix
analysis/
  short/            short files: model sizes, oracle headroom, shortest-output criterion, early abort, coverage
  offline/          frozen split, power analysis, failure mechanisms, static signals, cost floor, styles
  long/             padded files: decision criteria, confirmation, planner, Holm correction, pooled results
  real/             real files: integrity test, success, cost, damage
tests/              offline tests of the protocol and of the robust backend
outputs/            written by the analyses (archived outputs included)
```

## Requirements

Python 3.11 or later. Analyses and tests (no GPU):

```
pip install -r requirements.txt
```

The hidden tests of a few CanItEdit tasks need `z3-solver` and `autograd` (also in `requirements.txt`); without them those
tasks are excluded by the exclusion rule, as in the original runs for `78_llm_inference` (vLLM).

Generation additionally needs `torch`, `transformers`, `accelerate`, `bitsandbytes` and `datasets`
(see `requirements-generation.txt`). The archived runs used Python 3.13, torch 2.11.0 and transformers 5.20.2 on Kaggle.

## Quick start

```
python tests/test_editfmt.py          # protocol tests (parser, matcher, verifier, loop, oracle)
python tests/test_robust.py           # batch splitting, cache resumption, out-of-memory handling
python tests/test_thresholds.py       # Algorithm 1 reproduces the six recorded thresholds
python tests/test_adapted_prompt.py   # adapted prompt (src/adaptedprompt.py): reminder, prefill and oracle check offline
bash scripts/run_analyses.sh          # every analysis; results in outputs/*.txt and outputs/*.csv
```

`scripts/run_analyses.sh` takes about thirty-five minutes on two CPU cores; the scripts that re-run hidden tests use all CPU cores.
The scripts locate the package from their own path; set `EDITPLAN_ROOT` to use another copy of the data.

## From the logs to the paper

| Result | Script | Output |
|---|---|---|
| Short files, four Qwen2.5-Coder sizes and DeepSeek-Coder-6.7B: pass@1, application, truncations, retries, cost per solved task, completeness, early abort, oracle headroom, shortest-output selector | `analysis/short/model_sizes.py` | `outputs/model_sizes.csv` |
| Short files, 7B: oracle headroom (H1) | `analysis/short/h1_oracle_headroom.py` | |
| Short files, 7B: prompt overhead, retries, correctness once applied, shortest-output criterion (H3) | `analysis/short/h3_shortest_output.py` | |
| Short files, 7B: streaming early abort | `analysis/short/early_abort.py` | |
| Short files, 7B: coverage of the reference regions | `analysis/short/edit_coverage.py` | |
| Short files, 7B and 14B: results by file size | `analysis/short/by_file_size.py` | |
| Frozen exploration/confirmation split | `analysis/offline/split.py` | `data/split.json` |
| Power analysis and non-inferiority margin | `analysis/offline/power.py` | |
| Failure mechanisms: block autopsy, taxonomy, cross-tabulation, graft test | `analysis/offline/block_autopsy.py`, `failure_taxonomy.py`, `failure_crosstab.py`, `graft_test.py` | |
| Static failure guard and routing by complexity (AUROC) | `analysis/offline/static_signals.py` | |
| Cost floor of the formats | `analysis/offline/cost_floor.py` | |
| Results by instruction style | `analysis/offline/by_style.py` | `outputs/by_style.csv` |
| Padded files, 14B, exploration: decision criteria, damaged answers | `analysis/long/exploration_14b.py` | |
| Padded files, 14B: integrity classes and tolerant success | `analysis/long/integrity_classes_14b.py` | |
| Padded files, 14B: short versus padded files, planner preview | `analysis/long/short_vs_long_14b.py` | |
| Padded files, 14B: the same tasks at four lengths (short, 500, 1,000 and 2,000 tokens) | `analysis/long/length_levels_14b.py [exploration\|confirmation]` | |
| Padded files, 14B, confirmation: non-inferiority, integrity, cascade | `analysis/long/confirmation_14b.py` | |
| Length-threshold planner (frozen at 1,000 tokens) | `analysis/long/planner_confirmation_14b.py` | |
| Confirmatory hypotheses with Holm's correction (short and 2,000-token files); pooled 14B results | `analysis/long/holm_pooled_14b.py` | |
| Confirmatory hypotheses with Holm's correction on the full confirmation set (short, 1,000 and 2,000 tokens) | `analysis/long/extended_confirmation_14b.py` | |
| Report of one padded-file run | `analysis/long/model_report.py <run dir>` | |
| Pooled padded-file results, 7B and 14B | `analysis/long/pooled_7b_14b.py` | `outputs/pooled_7b_14b_L2000.csv` |
| Padded files, all runs: success, cost and short-to-long transitions under the test-only, tolerant and strict criteria | `analysis/long/criteria_by_length.py` | `outputs/criteria_by_length.csv` |
| Padded files, all runs: damage classes, changes confined to the padding task's own edit, search/replace blocks quoting surrounding code | `analysis/long/padding_audit.py` | `outputs/padding_audit.csv` |
| 14B: the rule under each criterion, with a fallback without retry; threshold sweeps on the exploration half | `analysis/long/rule_variants_14b.py` | `outputs/rule_variants_14b.csv` |
| Measured generation time of each format (from the notebook outputs) | `analysis/long/generation_times.py` | `results/generation_times.csv` |
| Planner as a procedure: threshold calibrated by length level per model, price scenario and criterion on the exploration half, applied unchanged to the confirmation half; fine-grained sweep as a sensitivity analysis | `analysis/long/calibration_procedure.py` | `outputs/calibration_procedure.csv` |
| Cost model with parameters measured on the exploration half: predicted break-even length and planner threshold; prediction of the 1,000-token level from short files and 2,000 tokens | `analysis/long/cost_model_threshold.py` | `outputs/cost_model_threshold.csv` |
| Length threshold versus learned routers (logistic regression, decision tree) using features known before generation: grouped cross-validation on the exploration half, transfer to the confirmation half | `analysis/long/learned_router.py` | `outputs/learned_router.csv` |
| Reference-free integrity guard (rules G1 and G3 from the original file, the instruction and the answer): flags on damaged and intact answers of every padded-file run | `analysis/long/integrity_guard.py` | `outputs/integrity_guard.csv` |
| Confirmatory hypotheses repeated under the strict, tolerant and test-only criteria on the same items and resamples (sensitivity analysis, Section 4.4) | `analysis/long/tolerant_sensitivity.py` | `outputs/tolerant_sensitivity.csv` |
| Attention fix checked on the 14B model: answers generated with and without the fix, compared character by character | `notebooks/attention_check.ipynb` | `results/attention_check/attention_check.csv` |
| Quantization control: Qwen2.5-Coder-7B in 16-bit and 4-bit precision on the short files | `analysis/short/quantization_control.py` | `outputs/quantization_control.csv` |
| Threshold of a new model frozen by Algorithm 1 on its exploration half, before its confirmation half is read | `analysis/long/freeze_threshold.py` | `outputs/threshold_<model>.json` |
| Confirmatory analysis of a new model (hypotheses fixed on 24 November): H-integrity, H-sr-long, H-cost and H-rule with Holm's correction, and the same tests under the tolerant and test-only criteria | `analysis/long/confirmation_new_model.py` | `outputs/confirmation_<model>.csv` |
| Paired tests with the task as unit: H-integrity by level and with a task-level sign-flip test, and the short-file format comparisons (sensitivity analysis) | `analysis/long/clustered_tests.py` | `outputs/clustered_tests.csv` |
| 14B at about 500 tokens: Algorithm 1 with and without this level, per-level decisions in both halves, and threshold plans on the confirmation half (exploratory) | `analysis/long/level500_14b.py` | `outputs/level500_14b.csv` |
| Pre-specified evaluation of the integrity guard on the three new model families (criteria fixed on 18 November), with the guarded pipeline | `analysis/long/guard_new_models.py` | `outputs/guard_new_models.csv` |
| Sensitivity analyses requested in review: Holm's correction across the four models with a confirmatory family, the confirmatory tests under the three criteria, and the threshold of Algorithm 1 under other cost-ratio and margin settings | `analysis/long/review_sensitivity.py` | `outputs/review_sensitivity.csv` |
| Answers on padded files that pass the tests but fail the strict criterion: damage classes, and a stratified sample with diffs for two independent human raters (labels and Cohen's kappa with `rating_agreement()`) | `analysis/long/rating_sheet.py` | `outputs/rating_sheet.md`, `outputs/rating_sheet.csv` |
| Two sensitivity runs fixed on 1 December before either was run: Qwen2.5-Coder-14B repeated with batch size 4, and DeepSeek-Coder-6.7B with the adapted prompt; prints "not run yet" until their results are in `results/long/` | `analysis/long/sensitivity_runs.py` | `outputs/sensitivity_runs.csv` |
| Real files (Aider's refactoring benchmark, 28 tasks): pre-specified integrity test per model with Holm's correction, check-only and strict success, cost, damage, guard G1 (runs in `results/real/<model>-<precision>`) | `analysis/real/real_files.py` | `outputs/real_files.csv` |
| Padded-file extension | `scripts/build_long.py`, `scripts/check_long.py` | `data/canitedit_long.jsonl` |
| Level of at least 500 tokens (exploratory; `build_long.py ... 500`) | `scripts/build_long.py`, `scripts/check_long.py` | `data/canitedit_long_L500.jsonl` |
| Real files: 28 tasks of Aider's refactoring benchmark (files of at most 16,000 characters) with mechanical reference solutions | `scripts/build_refactor.py <refactor-benchmark checkout>` | `data/aider_refactor.jsonl` |

Bootstrap intervals use fixed seeds, so every number is reproduced exactly.

The dated decisions of the study (split, margin, threshold, confirmation set) are listed in `docs/chronology.md`.

## Protocol in brief

* **Formats.** Both formats follow Aider's edit formats, adapted to one file and to answers without prose: the file name
  on one line, then a fenced block with the complete file (`whole`) or with SEARCH/REPLACE blocks (`sr`). Both share the
  system instructions (apart from the format description) and one example. The prompts are in `src/editfmt.py`
  (`SYSTEM`, `ONE_SHOT`, `user_message`, `feedback`) and were frozen before the reported runs.
* **Verification and retry.** Before application, the verifier checks block syntax, that each SEARCH section matches
  exactly one place, and that the result parses. A failed verification gives at most one retry with the verifier's
  message; the whole conversation is sent again and counted in full.
* **Decoding.** Greedy, repetition penalty 1.0. Outputs are limited to 2,048 tokens on short files, and to 4,096 (whole)
  and 2,048 (sr) tokens on padded files; a truncated output counts as a failure.
* **Success.** Short files: the hidden tests pass. Padded files: `passed_strict`, the tests pass and every piece of
  surrounding code is still present and contiguous in the final program (blank lines and leading or trailing spaces
  ignored).
* **Cost.** Input tokens plus w times output tokens over all attempts, with w = 1 and w = 5, and a scenario where the
  static prompt prefix of the first attempt is charged at 10%. Cost per solved task = total cost / problems solved.
* **Exclusions.** Fixed in advance: tasks whose tests measure execution time, and tasks whose reference solution fails at
  least once in three executions (4 tasks; 101 remain). One more task is excluded from the padded-file extension because
  its tests read the source of their own module.
* **Statistics.** Tasks are the unit of analysis. The split into an exploration half (50 tasks) and a confirmation half
  (51 tasks) was frozen before any analysis by half; thresholds and design choices were made on the exploration half.
  Intervals come from 4,000 task-bootstrap resamples; paired successes are compared with exact McNemar tests; Holm's
  correction is applied to the confirmatory hypotheses.

## Archived runs

| Run | Model (revision) | Precision | Batch | Problems |
|---|---|---|---|---|
| `short/qwen2.5-coder-1.5b-16bit` | Qwen/Qwen2.5-Coder-1.5B-Instruct (`2e1fd397`) | fp16 | 16 | 202 |
| `short/qwen2.5-coder-3b-16bit` | Qwen/Qwen2.5-Coder-3B-Instruct (`488639f1`) | fp16 | 16 | 202 |
| `short/qwen2.5-coder-7b-16bit` | Qwen/Qwen2.5-Coder-7B-Instruct (`c03e6d35`) | fp16 | 16 | 202 |
| `short/qwen2.5-coder-14b-4bit` | Qwen/Qwen2.5-Coder-14B-Instruct (`aedcc2d4`) | 4-bit NF4 | 16 | 202 |
| `short/deepseek-coder-6.7b-16bit` | deepseek-ai/deepseek-coder-6.7b-instruct (`e5d64add`) | fp16 | 4 | 202 |
| `long/qwen2.5-coder-14b-4bit_L1000_exploration` | Qwen/Qwen2.5-Coder-14B-Instruct (`aedcc2d4`) | 4-bit NF4 | 8 | 50 |
| `long/qwen2.5-coder-14b-4bit_L1000_confirmation` | Qwen/Qwen2.5-Coder-14B-Instruct (`aedcc2d4`) | 4-bit NF4 | 8 | 50 |
| `long/qwen2.5-coder-14b-4bit_L2000_exploration` | Qwen/Qwen2.5-Coder-14B-Instruct (`aedcc2d4`) | 4-bit NF4 | 8 | 50 |
| `long/qwen2.5-coder-14b-4bit_L2000_confirmation` | Qwen/Qwen2.5-Coder-14B-Instruct (`aedcc2d4`) | 4-bit NF4 | 8 | 50 |
| `long/qwen2.5-coder-7b-16bit_L2000_exploration` | Qwen/Qwen2.5-Coder-7B-Instruct (`c03e6d35`) | fp16 | 8 | 50 |
| `long/qwen2.5-coder-7b-16bit_L2000_confirmation` | Qwen/Qwen2.5-Coder-7B-Instruct (`c03e6d35`) | fp16 | 8 | 50 |
| `long/deepseek-coder-6.7b-16bit_L2000_exploration` | deepseek-ai/deepseek-coder-6.7b-instruct (`e5d64add`) | fp16 | 4 | 50 |

Full model revisions, library versions, GPU memory, timings and settings are in each `*_config.json`. The confirmation
half has 51 tasks on short files and 50 on padded files (one task excluded from the padded-file extension).

### Log format

Each line of a `*_whole.jsonl` or `*_sr.jsonl` file is one problem:

* `pid`, `task_id`, `style`, `change_kind`, `fmt`;
* `n_attempts`, `applied_first`, `strict_ok_first`, `applied`, `test_status`, `passed`;
* `input_tokens`, `output_tokens`, `total_tokens` (summed over attempts), `first_error`, `final_error`;
* `attempts`: for each attempt, the raw answer (`raw`), token counts, `finish` (`stop` or `length`), the verifier
  verdict (`ok`, `error`, `detail`, `level`, `strict_ok`, `n_blocks`);
* `final_code`, `stderr_tail`, `test_seconds`;
* padded files only: `level`, `intact`, `passed_tests_only`, `passed_strict` (on padded files `passed` equals `passed_strict`).

## Re-running the generations

1. Create a Kaggle notebook from `notebooks/short_files.ipynb` or `notebooks/long_files.ipynb`, with the accelerator
   *GPU T4 x2* and Internet on. For padded files, add `data/canitedit_long.jsonl` as a dataset.
2. Set the parameters of the first code cell (`MODEL_ID`, `LOAD_4BIT`, `BATCH_SIZE`; for padded files also `LEVELS` and
   `SHARD`) to the values of the run, then *Save Version > Save & Run All*.
3. Download the archive from the *Output* tab and place its files under `results/`.

`notebooks/screen_models.ipynb` screens candidate model families before a new family is added: checks without GPU
(configuration, license, size, chat template), then, for one candidate at a time, loading in 16-bit, a memory check, a
few exploration problems and a projection of the run time. Every candidate that passes all the checks is run; the success
rates it prints are not inclusion criteria.

The notebooks embed the modules of `src/`; after changing them, run `python scripts/build_notebooks.py`. Every generation
is cached as soon as it is finished, so an interrupted run can be resumed (see the first cell of each notebook).
Greedy decoding is deterministic for a given batch composition; floating-point kernels can differ with the batch
composition and the GPU, so regenerated outputs may differ marginally from the archived ones.

## Data and licences

* Code: MIT licence (`LICENSE`).
* CanItEdit (Cassano et al., `nuprl/CanItEdit` on the Hugging Face Hub): the test split is included in `data/canitedit/`
  and is the source of `data/canitedit_long.jsonl`. See `NOTICE` for its licence.
* The prompt format adapts Aider's edit-block format (Apache License 2.0); see `NOTICE`.
* `results/` contains outputs of the models listed above; see each model card for its licence.

## Citation

See `CITATION.cff`.
