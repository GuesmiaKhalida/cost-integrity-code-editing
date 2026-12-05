"""Build the Kaggle notebooks from the modules in src/ (the notebooks embed them with %%writefile).

usage: python scripts/build_notebooks.py
Writes notebooks/short_files.ipynb, notebooks/long_files.ipynb, notebooks/screen_models.ipynb,
notebooks/attention_check.ipynb and notebooks/real_files.ipynb.
"""
import hashlib
import os

import nbformat as nbf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_E = open(os.path.join(ROOT, "src", "editfmt.py")).read()
SRC_L = open(os.path.join(ROOT, "src", "longfiles.py")).read()
LONG_SHA = hashlib.sha256(open(os.path.join(ROOT, "data", "canitedit_long.jsonl"), "rb").read()).hexdigest()
SRC_R = open(os.path.join(ROOT, "src", "refactorfiles.py")).read()
SRC_A = open(os.path.join(ROOT, "src", "adaptedprompt.py")).read()
_REAL = os.path.join(ROOT, "data", "aider_refactor.jsonl")   # built by scripts/build_refactor.py
REAL_SHA = hashlib.sha256(open(_REAL, "rb").read()).hexdigest() if os.path.exists(_REAL) else "build data/aider_refactor.jsonl first"

DEVICE_CELL = '''import gc, re, torch
if "backend" in globals():   # free a model already loaded in this session
    del backend
    gc.collect(); torch.cuda.empty_cache()
print([torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
SDPA_PATCH = LF.patch_sdpa_gqa(torch)
print("attention patch (grouped-query attention without FlashAttention):", SDPA_PATCH)
_size = re.search(r"(\\d+(?:\\.\\d+)?)[bB]\\b", MODEL_ID.split("/")[-1])
device_map = {"": 0} if _size and float(_size.group(1)) <= 3 else "auto"   # above 3B parameters: split over both GPUs
t0 = time.time()
backend = LF.RobustBackend(MODEL_ID, batch_size=BATCH_SIZE, device_map=device_map,
                           load_4bit=LOAD_4BIT, revision=MODEL_REVISION,
                           cache_path=f"{OUT_DIR}/gen_cache_{TAG}.jsonl", cache_inputs=CACHE_INPUTS)
print("generations taken from earlier runs:", len(backend.cache))
print(f"model loaded in {time.time() - t0:.0f} s", backend.settings)'''

CACHE_CELL_TAIL = '''CACHE_INPUTS = sorted(glob.glob("/kaggle/input/**/gen_cache*.jsonl", recursive=True))
print("generations to resume (input files):", {os.path.basename(c): sum(1 for _ in open(c)) for c in CACHE_INPUTS} or "none")
if EXPECT_CACHE:
    assert any(os.path.basename(c) == f"gen_cache_{TAG}.jsonl" for c in CACHE_INPUTS), (
        f"EXPECT_CACHE = True but gen_cache_{TAG}.jsonl is not an input: add it (Add Input > Upload) "
        "or set EXPECT_CACHE = False to start from scratch.")'''

RESUME_MD = ("**Resuming an interrupted run:** every generation is saved as soon as it is finished "
             "(`gen_cache_<tag>.jsonl` in the output folder). Download that file from the *Output* tab of the interrupted "
             "version, add it as a dataset (*Add Input > Upload*), set `EXPECT_CACHE = True` and run again with the same "
             "parameters: only the missing generations are produced.")


def notebook(cells):
    nb = nbf.v4.new_notebook()
    nb.cells = [nbf.v4.new_markdown_cell(c[1]) if c[0] == "md" else nbf.v4.new_code_cell(c[1]) for c in cells]
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.metadata["language_info"] = {"name": "python"}
    return nb


# ---------------------------------------------------------------------------------------------------------------
# Short files (CanItEdit, 101 tasks x 2 instruction styles)
# ---------------------------------------------------------------------------------------------------------------
short = [
    ("md", """# CanItEdit, short files: whole-file rewriting versus search/replace

One open model used without fine-tuning, CanItEdit (105 tasks x 2 instruction styles; 4 tasks excluded by a rule fixed
in advance), two output formats:
- **whole**: the model rewrites the whole file;
- **sr**: the model only writes SEARCH/REPLACE blocks.

For each problem the notebook records pass@1 on the hidden tests (greedy decoding), whether the edit applies (strict and
lenient matcher), and input and output tokens **including retries** (at most one retry, with the verifier's message).
Every attempt is logged, so any strategy (cascade, threshold rule, oracle) can be recomputed offline.

Output archive: `short_<model>-<precision>.zip`, with `short_<model>-<precision>_{whole,sr}.jsonl`, the run configuration and
the task features.

**Kaggle settings:** Accelerator **GPU T4 x2**, Internet **on**. Start from a fresh session (*Run > Restart session*): loading
a second model in the same session saturates GPU memory.

""" + RESUME_MD),
    ("code", '''# ---- Parameters ----
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")   # before importing torch
MODEL_ID = "Qwen/Qwen2.5-Coder-7B-Instruct"
MODEL_REVISION = None      # pin a commit for reproducibility (the revision used is recorded in the configuration)
DATASET_REVISION = None
LOAD_4BIT = False          # True for the 14B model (the only way to fit it on 2 x T4)
BATCH_SIZE = 16            # 4 for models without grouped-query attention (e.g. DeepSeek-Coder-6.7B); halved automatically on out-of-memory
MAX_RETRIES = 1            # retries after an edit that cannot be applied
MAX_NEW_TOKENS = 2048      # the longest reference solution has 1,592 tokens; a truncated output counts as a failure
APPLY_MODE = "lenient"     # "strict": exact matches only (the strict rate is recorded in both cases)
TEST_TIMEOUT = 60          # seconds per program
SMOKE_N = 12               # problems of the smoke test
RUN_FULL = True            # False: stop after the smoke test
EXPECT_CACHE = False       # True to resume an interrupted run (stops at once if no gen_cache*.jsonl is an input)
OUT_DIR = "/kaggle/working/short"
TAG = "short_" + MODEL_ID.split("/")[-1].lower().replace("-instruct", "") + ("-4bit" if LOAD_4BIT else "-16bit")'''),
    ("code", "!pip install -q z3-solver autograd flask coverage bitsandbytes"),
    ("code", "%%writefile editfmt.py\n" + SRC_E),
    ("code", "%%writefile longfiles.py\n" + SRC_L),
    ("code", '''import glob, importlib, json, time
import pandas as pd
import editfmt as E, longfiles as LF
importlib.reload(E); importlib.reload(LF)
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40)
os.makedirs(OUT_DIR, exist_ok=True)
print("run:", TAG)
problems = E.load_canitedit(DATASET_REVISION)
tasks = {}
for p in problems:
    tasks.setdefault(p["task_id"], p)
print(len(problems), "problems,", len(tasks), "tasks ; data fingerprint:", E.dataset_fingerprint(problems))
''' + CACHE_CELL_TAIL),
    ("md", """## Checks without GPU

1. The **reference** SEARCH/REPLACE blocks (computed from `before` and `after`) rebuild `after` exactly with the strict
   matcher: 105/105 expected.
2. Exclusion rule fixed in advance, applied to both formats: a task is excluded if (a) its tests measure execution time,
   or (b) its reference solution fails at least once in 3 executions here. The `before` programs must fail the tests.
3. End to end with an "oracle model" that answers the reference solution: pass@1 = 1.000 expected for both formats."""),
    ("code", '''gold_ok = {t: E.apply_sr(p["before"], E.gold_sr_blocks(p["before"], p["after"]), "strict")[0]
              == E.from_lines(E.to_lines(p["after"])) for t, p in tasks.items()}
print("1. reference blocks -> after:", sum(gold_ok.values()), "/", len(gold_ok))

t0 = time.time()
EXCLUSION_REASONS = E.exclusions(tasks, runs=3, timeout=TEST_TIMEOUT)
EXCLUDED = set(EXCLUSION_REASONS)
ref_before = dict(zip(tasks, E.run_many([(p["before"], p["tests"]) for p in tasks.values()], TEST_TIMEOUT)))
before_pass = sorted(t for t, r in ref_before.items() if r["status"] == "pass" and t not in EXCLUDED)
print(f"2. reference checks in {time.time() - t0:.0f} s ; tasks excluded from both formats:")
for t, why in EXCLUSION_REASONS.items():
    print(f"   --- {t}: {why}")
print("   'before' programs that already pass the tests (abnormal):", before_pass)

ob = E.OracleBackend(problems)
for fmt in E.FORMATS:
    r, _ = E.run_format(problems, fmt, ob, test_timeout=TEST_TIMEOUT, log=lambda *a: None)
    kept = [x for x in r if x["task_id"] not in EXCLUDED]
    print(f"3. oracle {fmt}: pass@1 = {sum(x['passed'] for x in kept) / len(kept):.3f} on {len(kept)} problems")'''),
    ("md", "## Model and task features"),
    ("code", DEVICE_CELL + '''

feats = {p["pid"]: E.task_features(p, backend.count_tokens) for p in problems}
F = pd.DataFrame(feats.values())
F.to_csv(f"{OUT_DIR}/features.csv", index=False)
per_task = F[F.pid.str.endswith("::descriptive")]
print("Size of the 'before' files (model tokens), one row per task:")
print(per_task[["before_lines", "before_tokens", "gold_changed_lines", "gold_frac_changed",
                "gold_sr_tokens", "gold_whole_tokens"]].describe(percentiles=[.1, .25, .5, .75, .9]).round(2))
print("share of files under 300 tokens:", round((per_task.before_tokens < 300).mean(), 3))
print("share of tasks where the reference diff is shorter than the whole file:", round(per_task.gold_sr_shorter.mean(), 3))'''),
    ("md", "## Smoke test (to inspect before the full run)\n\nCheck that the outputs are normal code and that the SEARCH/REPLACE blocks have the right form."),
    ("code", '''smoke = [p for p in problems if p["task_id"] not in EXCLUDED][:SMOKE_N]
for fmt in E.FORMATS:
    r, m = E.run_format(smoke, fmt, backend, max_retries=MAX_RETRIES, max_new_tokens=MAX_NEW_TOKENS,
                        apply_mode=APPLY_MODE, test_timeout=TEST_TIMEOUT)
    E.save_jsonl(f"{OUT_DIR}/smoke_{TAG}_{fmt}.jsonl", r)
    print(f"===== {fmt} | example applied at the first attempt:")
    ok = [x for x in r if x["applied_first"]]
    print(ok[0]["attempts"][0]["raw"][:600] if ok else "(none)")
    for x in r:
        if not x["applied_first"]:
            raw = x["attempts"][0]["raw"]
            print(f"----- {fmt} | {x['pid']} | first error: {x['first_error']} | {len(raw)} characters")
            print(raw[:450] + ("\\n[...]\\n" + raw[-250:] if len(raw) > 700 else raw[450:]))
    errs = pd.Series([x["first_error"] or "ok" for x in r]).value_counts().to_dict()
    print(f"--> {fmt}: first attempt {errs}")
    print(f"--> {fmt}: {sum(x['passed'] for x in r)}/{len(r)} passed, "
          f"{sum(x['output_tokens'] for x in r) / len(r):.0f} output tokens on average, {m['generation_seconds']} s\\n")'''),
    ("md", "## Full run\n\nThe complete logs (raw outputs, errors, tokens per attempt) are written to `OUT_DIR` after each format."),
    ("code", '''assert RUN_FULL, "RUN_FULL = False: stopped after the smoke test"
run_problems = [p for p in problems if p["task_id"] not in EXCLUDED]
all_rows, metas = [], {}
for fmt in E.FORMATS:
    rows, meta = E.run_format(run_problems, fmt, backend, max_retries=MAX_RETRIES,
                              max_new_tokens=MAX_NEW_TOKENS, apply_mode=APPLY_MODE, test_timeout=TEST_TIMEOUT)
    E.save_jsonl(f"{OUT_DIR}/{TAG}_{fmt}.jsonl", rows)
    all_rows += rows
    metas[fmt] = meta

config = {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "model": backend.settings,
          "dataset_fingerprint": E.dataset_fingerprint(problems), "dataset_revision": DATASET_REVISION,
          "n_problems": len(run_problems), "excluded_tasks": EXCLUSION_REASONS,
          "settings": {"max_retries": MAX_RETRIES, "max_new_tokens": MAX_NEW_TOKENS,
                       "apply_mode": APPLY_MODE, "test_timeout": TEST_TIMEOUT},
          "backend": {"longfiles": LF.__version__, "generations_from_cache": backend.cache_hits,
                      "final_batch_size": backend.batch_size, "sdpa_gqa_patch": SDPA_PATCH,
                      "single_prompt_oom_failures": getattr(backend, "oom_count", 0)},
          "runs": metas, "environment": E.environment_info()}
with open(f"{OUT_DIR}/{TAG}_config.json", "w") as f:
    json.dump(config, f, indent=2, ensure_ascii=False)
print(json.dumps(metas, indent=1))'''),
    ("md", """## Analysis

95% intervals by resampling **tasks** (both styles of a task stay together). Weighted cost: input + w x output, with w = 1
and w = 5 (order of magnitude of the output/input price ratio of commercial APIs); a retry sends the whole conversation
again, counted without caching."""),
    ("code", '''summ = E.summary_table(all_rows); summ.to_csv(f"{OUT_DIR}/{TAG}_summary.csv")
display(summ)
display(E.summary_table(all_rows, by=("fmt", "style")))
display(E.error_table(all_rows))
print(json.dumps(E.paired_test(all_rows), indent=1))
st = E.strategy_outcomes(all_rows, feats)
st.to_csv(f"{OUT_DIR}/{TAG}_strategies_by_problem.csv", index=False)
tab = E.strategy_table(st)
tab.to_csv(f"{OUT_DIR}/{TAG}_strategies.csv")
display(tab)
fixed = ["always_whole", "always_sr", "cascade_sr_then_whole"]
for w in ("1", "5"):
    col = f"cost_per_solved_w{w}"
    best = tab.loc[fixed, col].idxmin()
    gain = 1 - tab.loc["oracle", col] / tab.loc[best, col]
    print(f"w={w}: best fixed strategy = {best} ; the oracle would be {gain:.1%} cheaper "
          f"(maximum margin a selector could recover)")'''),
    ("code", '''import shutil
archive = shutil.make_archive(f"/kaggle/working/{TAG}", "zip", OUT_DIR)
print("Archive to download (Output tab):", archive)'''),
]

# ---------------------------------------------------------------------------------------------------------------
# Long files (canitedit_long.jsonl)
# ---------------------------------------------------------------------------------------------------------------
long = [
    ("md", """# CanItEdit, long files: whole-file rewriting versus search/replace

Same protocol as the short-file notebook (module `editfmt`, same prompts, same applicator, same retries), applied to the
long-file extension of CanItEdit: the code of each task is embedded in real code taken from other tasks
(`canitedit_long.jsonl`, 100 tasks x 2 lengths, about 1,000 and 2,000 tokens).

**Main criterion: `passed_strict`** = tests passed **and** surrounding code intact. An answer that deletes or rewrites code
unrelated to the request fails, even if the tests pass. The test-only result is recorded as well.

Output archive: `long_<model>-<precision>_L<level>_<half>.zip`.

**Before running:**
1. *Add Input > Upload* the file `canitedit_long.jsonl` (a Kaggle dataset with this single file).
2. Accelerator **GPU T4 x2**, Internet **on**.
3. One version per model **and per half** (*Save Version > Save & Run All*), changing only `SHARD` in the parameters.

**Memory:** right after the model is loaded, a one-minute check processes the longest possible prompt in a single pass;
if it fails, the run stops at once. A prompt that would still not fit is recorded as a failure (`finish = "oom"`) without
stopping the run.

""" + RESUME_MD),
    ("code", '''# ---- Parameters ----
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")   # before importing torch
MODEL_ID = "Qwen/Qwen2.5-Coder-14B-Instruct"
LOAD_4BIT = True           # True for the 14B model (the only way to fit it on 2 x T4)
MODEL_REVISION = None
BATCH_SIZE = 8             # 2 for models without grouped-query attention (e.g. DeepSeek-Coder-6.7B); halved automatically on out-of-memory
MAX_RETRIES = 1
MAX_NEW_TOKENS = {"whole": 4096, "sr": 2048}   # whole: the longest long reference has about 3,000 tokens; a truncated output fails
APPLY_MODE = "lenient"
TEST_TIMEOUT = 60
LEVELS = [2000]            # [1000] or [2000]
STYLES = ["descriptive"]   # descriptive instructions only: with surrounding code, a lazy instruction becomes ambiguous
SHARD = "exploration"      # "exploration" or "confirmation" (frozen split); "all" = the 100 tasks
SMOKE_N = 4
RUN_FULL = True
EXPECT_CACHE = False       # True to resume an interrupted run (stops at once if no gen_cache*.jsonl is an input)
PROMPT_VARIANT = None      # None: frozen prompts v0.3.0 (every run of the main study); "adapted-a1": sensitivity run (adaptedprompt.py)
TAG_SUFFIX = ""            # appended to the file tag of a repeated run, e.g. "_batch4"
OUT_DIR = "/kaggle/working/long"
EXPECTED_SHA256 = "''' + LONG_SHA + '''"'''),
    ("code", "!pip install -q z3-solver autograd flask coverage bitsandbytes"),
    ("code", "%%writefile editfmt.py\n" + SRC_E),
    ("code", "%%writefile longfiles.py\n" + SRC_L),
    ("code", "%%writefile adaptedprompt.py\n" + SRC_A),
    ("code", '''import glob, hashlib, importlib, json, time
import pandas as pd
import editfmt as E, longfiles as LF, adaptedprompt as AP
importlib.reload(E); importlib.reload(LF); importlib.reload(AP)
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40)
os.makedirs(OUT_DIR, exist_ok=True)

found = glob.glob("/kaggle/input/**/canitedit_long.jsonl", recursive=True)
assert found, "canitedit_long.jsonl not found: add it as a dataset (Add Input)."
DATA_PATH = found[0]
sha = hashlib.sha256(open(DATA_PATH, "rb").read()).hexdigest()
print(DATA_PATH, "| sha256", sha[:16], "OK" if sha == EXPECTED_SHA256 else "DIFFERENT FROM THE EXPECTED VERSION")
assert sha == EXPECTED_SHA256, "canitedit_long.jsonl differs from the expected version: add only the intended dataset as input."
assert LF.split_fingerprint() == LF.SPLIT_FINGERPRINT, "split modified"
problems = LF.select_shard(LF.load_long(DATA_PATH, styles=STYLES, levels=LEVELS), SHARD)
TAG = ("long_" + MODEL_ID.split("/")[-1].lower().replace("-instruct", "") + ("-4bit" if LOAD_4BIT else "-16bit")
       + "_L" + "-".join(map(str, LEVELS)) + "_" + SHARD + ("_" + PROMPT_VARIANT if PROMPT_VARIANT else "") + TAG_SUFFIX)
print("half:", SHARD, "| split", LF.split_fingerprint(), "| file tag:", TAG)
tasks = {}
for p in problems:
    tasks.setdefault(p["pid"].split("::")[0], p)
print(len(problems), "problems ;", len(tasks), "long files ; levels", LEVELS, "; styles", STYLES)
''' + CACHE_CELL_TAIL),
    ("md", """## Checks without GPU

1. Reference blocks -> long solution, exactly; surrounding code intact in the reference programs.
2. Same exclusion rule as on short files (reference failing at least once in 3 executions); the `before` programs must fail.
3. End to end with the "oracle model": `passed_strict` = 1.000 expected for both formats."""),
    ("code", '''ok_gold = sum(E.apply_sr(p["before"], E.gold_sr_blocks(p["before"], p["after"]), "strict")[0]
              == E.from_lines(E.to_lines(p["after"])) for p in tasks.values())
ok_int = sum(LF.padding_intact(p["after"], p["padding"]) and LF.padding_intact(p["before"], p["padding"]) for p in tasks.values())
print(f"1. reference blocks -> solution: {ok_gold}/{len(tasks)} ; surrounding code intact: {ok_int}/{len(tasks)}")

t0 = time.time()
EXCLUSION_REASONS = E.exclusions(tasks, runs=3, timeout=TEST_TIMEOUT)
EXCLUDED = set(EXCLUSION_REASONS)
ref_before = dict(zip(tasks, E.run_many([(p["before"], p["tests"]) for p in tasks.values()], TEST_TIMEOUT)))
before_pass = sorted(t for t, r in ref_before.items() if r["status"] == "pass" and t not in EXCLUDED)
print(f"2. reference checks in {time.time() - t0:.0f} s ; excluded from both formats:")
for t, why in EXCLUSION_REASONS.items():
    print(f"   --- {t}: {why}")
print("   'before' programs that already pass the tests (abnormal):", before_pass)

run_problems = [p for p in problems if p["pid"].split("::")[0] not in EXCLUDED]
ob = E.OracleBackend(run_problems)
for fmt in E.FORMATS:
    r, _ = E.run_format(run_problems, fmt, ob, max_new_tokens=MAX_NEW_TOKENS[fmt], test_timeout=TEST_TIMEOUT, log=lambda *a: None)
    r = LF.add_integrity(r, run_problems)
    print(f"3. oracle {fmt}: passed_strict = {sum(x['passed_strict'] for x in r) / len(r):.3f} on {len(r)} problems")'''),
    ("md", "## Model and task features"),
    ("code", DEVICE_CELL + '''
if PROMPT_VARIANT:   # sensitivity run only: format reminder and prefill of adaptedprompt.py
    backend = AP.adapt(backend, PROMPT_VARIANT)
print("prompt:", backend.settings.get("prompt_variant", "frozen, editfmt " + E.__version__))

feats = {p["pid"]: E.task_features(p, backend.count_tokens) for p in run_problems}
F = pd.DataFrame(feats.values()); F["level"] = F.pid.str.extract(r"@L(\\d+)").astype(int)
F.to_csv(f"{OUT_DIR}/features_long.csv", index=False)
print(F.groupby("level")[["before_tokens", "gold_changed_lines", "gold_sr_tokens", "gold_whole_tokens"]].describe(percentiles=[.5]).round(0).T)'''),
    ("md", """## Memory check (about 1 min)

A single prompt of the longest possible length: the longest retry prompt (longest file + maximum output + error message)
plus the maximum output of the retry, processed in one pass. This is more demanding than the actual generation. If the
check fails, the run stops here, after a few minutes."""),
    ("code", '''n_max = int(F.before_tokens.max()) + 2 * MAX_NEW_TOKENS["whole"] + 400
base = max((p["before"] for p in run_problems), key=len)
ids = backend.tok(base * (n_max // max(backend.count_tokens(base), 1) + 2), add_special_tokens=False)["input_ids"][:n_max]
probe = backend.tok.decode(ids)
for i in range(torch.cuda.device_count()):
    torch.cuda.reset_peak_memory_stats(i)
t0, oom = time.time(), False
try:
    backend._gen_batch([probe], 1)
except torch.cuda.OutOfMemoryError:
    oom = True
backend._free()
peak = {f"cuda:{i}": round(torch.cuda.max_memory_allocated(i) / 2**30, 1) for i in range(torch.cuda.device_count())}
total = {f"cuda:{i}": round(torch.cuda.get_device_properties(i).total_memory / 2**30, 1) for i in range(torch.cuda.device_count())}
print(f"prompt of {len(ids)} tokens processed in {time.time() - t0:.0f} s ; peak memory (GiB): {peak} of {total}")
assert not oom, "Memory check failed: the full generation would fail as well (reduce BATCH_SIZE or use LOAD_4BIT = True)."'''),
    ("md", "## Smoke test (to inspect)"),
    ("code", '''smoke = run_problems[:SMOKE_N]   # smoke generations are cached and reused by the full run
for fmt in E.FORMATS:
    r, m = E.run_format(smoke, fmt, backend, max_retries=MAX_RETRIES, max_new_tokens=MAX_NEW_TOKENS[fmt],
                        apply_mode=APPLY_MODE, test_timeout=TEST_TIMEOUT)
    r = LF.add_integrity(r, smoke)
    E.save_jsonl(f"{OUT_DIR}/smoke_{TAG}_{fmt}.jsonl", r)
    for x in r:
        raw = x["attempts"][0]["raw"]
        print(f"----- {fmt} | {x['pid']} | tests: {x['test_status']} | intact: {x['intact']} | first error: {x['first_error']} | {x['output_tokens']} output tokens")
        print(raw[:300] + ("\\n[...]\\n" + raw[-200:] if len(raw) > 600 else ""))
    print(f"--> {fmt}: {sum(x['passed_strict'] for x in r)}/{len(r)} passed (strict), {m['generation_seconds']} s\\n")'''),
    ("md", "## Full run\n\nThe logs are written after each format. Main criterion: `passed_strict`."),
    ("code", '''assert RUN_FULL, "RUN_FULL = False: stopped after the smoke test"
all_rows, metas = [], {}
for fmt in E.FORMATS:
    rows, meta = E.run_format(run_problems, fmt, backend, max_retries=MAX_RETRIES,
                              max_new_tokens=MAX_NEW_TOKENS[fmt], apply_mode=APPLY_MODE, test_timeout=TEST_TIMEOUT)
    rows = LF.add_integrity(rows, run_problems)
    for x in rows:
        x["passed"] = x["passed_strict"]          # on long files, the main criterion replaces the test-only result
    E.save_jsonl(f"{OUT_DIR}/{TAG}_{fmt}.jsonl", rows)
    all_rows += rows
    metas[fmt] = meta

config = {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "model": backend.settings,
          "dataset_sha256": sha, "levels": LEVELS, "styles": STYLES, "shard": SHARD,
          "split_fingerprint": LF.split_fingerprint(), "longfiles": LF.__version__,
          "generations_from_cache": backend.cache_hits, "final_batch_size": backend.batch_size,
          "sdpa_gqa_patch": SDPA_PATCH, "single_prompt_oom_failures": getattr(backend, "oom_count", 0),
          "n_problems": len(run_problems), "excluded": EXCLUSION_REASONS,
          "settings": {"max_retries": MAX_RETRIES, "max_new_tokens": MAX_NEW_TOKENS,
                       "apply_mode": APPLY_MODE, "test_timeout": TEST_TIMEOUT,
                       "main_metric": "passed_strict = tests passed and surrounding code intact"},
          "runs": metas, "environment": E.environment_info()}
with open(f"{OUT_DIR}/{TAG}_config.json", "w") as f:
    json.dump(config, f, indent=2, ensure_ascii=False)
print(json.dumps(metas, indent=1))
print("prompts recorded as failures for lack of memory:", getattr(backend, "oom_count", 0))'''),
    ("md", "## Analysis"),
    ("code", '''D = pd.DataFrame([{k: x[k] for k in ("pid", "fmt", "level", "passed_strict", "passed_tests_only", "intact",
                                       "applied", "input_tokens", "output_tokens", "total_tokens")} for x in all_rows])
summ = D.groupby(["fmt", "level"]).agg(n=("pid", "size"), strict_success=("passed_strict", "mean"),
                                       test_only_success=("passed_tests_only", "mean"), intact=("intact", "mean"),
                                       applied=("applied", "mean"), input_tokens=("input_tokens", "mean"),
                                       output_tokens=("output_tokens", "mean"), total_tokens=("total_tokens", "mean"),
                                       solved=("passed_strict", "sum"), sum_tokens=("total_tokens", "sum"))
summ["tokens_per_solved_task"] = summ.sum_tokens / summ.solved.clip(lower=1)
summ = summ.drop(columns=["sum_tokens"]).round(3); summ.to_csv(f"{OUT_DIR}/{TAG}_summary.csv"); display(summ)
display(E.error_table(all_rows))
print(json.dumps(E.paired_test(all_rows), indent=1))
st = E.strategy_outcomes(all_rows)
st.to_csv(f"{OUT_DIR}/{TAG}_strategies_by_problem.csv", index=False)
tab = E.strategy_table(st); tab.to_csv(f"{OUT_DIR}/{TAG}_strategies.csv"); display(tab)'''),
    ("code", '''import shutil
archive = shutil.make_archive(f"/kaggle/working/{TAG}", "zip", OUT_DIR)
print("Archive to download (Output tab):", archive)'''),
]

# ---------------------------------------------------------------------------------------------------------------
# Screening of candidate model families (interactive session, exploration problems only)
# ---------------------------------------------------------------------------------------------------------------
SCREEN_STAGE_A = '''def stage_a(model_id: str, probe: dict) -> dict:
    """Feasibility checks A1 to A3 of one candidate, from its Hub metadata, configuration and tokenizer."""
    from transformers import AutoConfig, AutoTokenizer
    r = {"model_id": model_id}
    try:
        from huggingface_hub import model_info
        info = model_info(model_id)
        card = info.card_data.to_dict() if info.card_data else {}
        r.update(revision=info.sha, license=str(card.get("license", "")).lower(), gated=bool(info.gated),
                 created=str(info.created_at)[:10] if info.created_at else None,
                 parameters_b=round(info.safetensors.total / 1e9, 2) if info.safetensors else None)
    except Exception as e:
        r["hub_error"] = f"{type(e).__name__}: {e}"[:300]
    try:
        cfg = AutoConfig.from_pretrained(model_id)
        heads, kv = getattr(cfg, "num_attention_heads", None), getattr(cfg, "num_key_value_heads", None)
        r.update(config_ok=True, architecture=(cfg.architectures or ["?"])[0], model_type=cfg.model_type,
                 weights_dtype=str(getattr(cfg, "dtype", None) or getattr(cfg, "torch_dtype", None)),
                 context=getattr(cfg, "max_position_embeddings", None),
                 grouped_query_attention=bool(heads and kv and kv < heads),
                 experts=getattr(cfg, "num_experts", None) or getattr(cfg, "num_local_experts", None))
    except Exception as e:
        r.update(config_ok=False, config_error=f"{type(e).__name__}: {e}"[:300])
    try:
        tok = AutoTokenizer.from_pretrained(model_id)
        text = tok.apply_chat_template(E.build_messages("sr", probe["before"], probe["instruction"]),
                                       tokenize=False, add_generation_prompt=True)
        r.update(template_ok=True, system_message_rendered=E.SYSTEM["sr"][:80] in text,
                 template_mentions_thinking="think" in (tok.chat_template or "").lower(),
                 longest_prompt_tokens=len(tok(text, add_special_tokens=False)["input_ids"]))
    except Exception as e:
        r.update(template_ok=False, template_error=f"{type(e).__name__}: {e}"[:300])
    r["A1"] = bool(r.get("config_ok") and r.get("template_ok"))
    r["A2"] = bool(r.get("license") in LICENSES and (r.get("parameters_b") or 1e9) <= MAX_PARAMS_B
                   and (r.get("context") or 0) >= MIN_CONTEXT)
    r["A3"] = bool(r.get("system_message_rendered"))
    r["stage_a_passed"] = r["A1"] and r["A2"] and r["A3"]
    return r


if STAGE == "A":
    probe = max(long_problems or problems, key=lambda p: len(p["before"]))
    A = pd.DataFrame([stage_a(m, probe) for m in CANDIDATES])
    display(A.set_index("model_id").T)
    A.to_json(f"{OUT_DIR}/stage_a.json", orient="records", indent=1, force_ascii=False)
    print("passed stage A:", A.loc[A.stage_a_passed, "model_id"].tolist())'''

SCREEN_LOAD = '''assert STAGE == "B", "Stage A finished: set STAGE = 'B' and the accelerator to GPU T4 x2 for stage B."
assert long_problems, "canitedit_long.jsonl is needed for stage B: add it as input (Add Input)."
import gc, torch


def degenerate(text: str, tok, window: int = 64) -> bool:
    """True for an empty answer, or one whose last ``window`` tokens are mostly a single repeated token."""
    if not text.strip():
        return True
    tail = tok(text, add_special_tokens=False)["input_ids"][-window:]
    return len(tail) == window and max(tail.count(t) for t in set(tail)) > window // 2


MODEL_ID = CANDIDATES[CANDIDATE]
TAG = "screen_" + MODEL_ID.split("/")[-1].lower()
from huggingface_hub import constants as _hub
for _other in CANDIDATES:   # free the disk: the weights of the other candidates are not needed in this kernel
    if _other != MODEL_ID:
        shutil.rmtree(os.path.join(_hub.HF_HUB_CACHE, "models--" + _other.replace("/", "--")), ignore_errors=True)
print("free disk space (GiB):", round(shutil.disk_usage("/").free / 2**30, 1))
print("candidate:", MODEL_ID, "|", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
SDPA_PATCH = LF.patch_sdpa_gqa(torch)
res = {"model_id": MODEL_ID, "sdpa_gqa_patch": SDPA_PATCH, "batch_size": BATCH_SIZE}
t0 = time.time()
try:
    backend = LF.RobustBackend(MODEL_ID, batch_size=BATCH_SIZE, device_map="auto", load_4bit=False)
    res.update(B1=True, load_seconds=round(time.time() - t0), settings=backend.settings)
except Exception as e:
    res.update(B1=False, load_error=f"{type(e).__name__}: {e}"[:400])
print(json.dumps(res, indent=1, default=str))'''

SCREEN_MEMORY = '''if res["B1"]:   # B2: the longest possible prompt (longest file + two maximal outputs + error message), single pass
    n_max = max(backend.count_tokens(p["before"]) for p in long_problems) + 2 * MAX_NEW_TOKENS["whole"] + 400
    base = max((p["before"] for p in long_problems), key=len)
    ids = backend.tok(base * (n_max // max(backend.count_tokens(base), 1) + 2), add_special_tokens=False)["input_ids"][:n_max]
    for i in range(torch.cuda.device_count()):
        torch.cuda.reset_peak_memory_stats(i)
    t0, oom = time.time(), False
    try:
        backend._gen_batch([backend.tok.decode(ids)], 1)
    except torch.cuda.OutOfMemoryError:
        oom = True
    backend._free()
    res.update(B2=not oom, memory_check_tokens=len(ids), memory_check_seconds=round(time.time() - t0),
               peak_memory_gib={f"cuda:{i}": round(torch.cuda.max_memory_allocated(i) / 2**30, 1)
                                for i in range(torch.cuda.device_count())})
    print({k: res[k] for k in ("B2", "memory_check_tokens", "memory_check_seconds", "peak_memory_gib")})'''

SCREEN_RUNS = '''runs = {}
if res["B1"] and res.get("B2"):
    sets = {"short": (problems[:N_SHORT], {"whole": MAX_NEW_TOKENS["short"], "sr": MAX_NEW_TOKENS["short"]}),
            "long": (long_problems[:N_LONG], {"whole": MAX_NEW_TOKENS["whole"], "sr": MAX_NEW_TOKENS["sr"]})}
    for name, (subset, limits) in sets.items():
        for fmt in E.FORMATS:
            rows, meta = E.run_format(subset, fmt, backend, max_retries=1, max_new_tokens=limits[fmt],
                                      test_timeout=TEST_TIMEOUT)
            if name == "long":
                rows = LF.add_integrity(rows, subset)
            E.save_jsonl(f"{OUT_DIR}/{TAG}_{name}_{fmt}.jsonl", rows)
            attempts = [a for x in rows for a in x["attempts"]]
            runs[f"{name}_{fmt}"] = {
                "n": len(rows), "generation_seconds": meta["generation_seconds"],
                "seconds_per_problem": meta["generation_seconds"] / len(rows),
                "degenerate_answers": sum(degenerate(a["raw"], backend.tok) for a in attempts),
                "reasoning_blocks": sum("<think>" in a["raw"] for a in attempts),
                "truncated_attempts": sum(a.get("finish") == "length" for a in attempts),
                "valid_python_first": sum(E.syntax_error(E.extract_code(x["attempts"][0]["raw"])) is None for x in rows),
                # recorded only, not selection criteria
                "applied_first": sum(x["applied_first"] for x in rows),
                "passed": sum(x.get("passed_strict", x["passed"]) for x in rows),
                "mean_output_tokens": round(sum(x["output_tokens"] for x in rows) / len(rows))}
            print(name, fmt, runs[f"{name}_{fmt}"])
    print("example answer (short, sr, first attempt):")
    print(E.load_jsonl(f"{OUT_DIR}/{TAG}_short_sr.jsonl")[0]["attempts"][0]["raw"][:800])'''

SCREEN_VERDICT = '''if runs:
    hours = {"short_run": (runs["short_whole"]["seconds_per_problem"] + runs["short_sr"]["seconds_per_problem"]) * 202 / 3600,
             "long_half": (runs["long_whole"]["seconds_per_problem"] + runs["long_sr"]["seconds_per_problem"]) * 50 / 3600}
    res.update(projected_hours={k: round(v, 2) for k, v in hours.items()},
               B3=(all(r["degenerate_answers"] == 0 and r["reasoning_blocks"] == 0 for r in runs.values())
                   and runs["short_whole"]["valid_python_first"] >= runs["short_whole"]["n"] / 2),
               B4=all(hours[k] <= MAX_HOURS[k] for k in hours))
for key in ("B2", "B3", "B4"):
    res.setdefault(key, False)
res["stage_b_passed"] = all(res[k] for k in ("B1", "B2", "B3", "B4"))
res.update(runs=runs, date=time.strftime("%Y-%m-%d %H:%M:%S"), environment=E.environment_info())
with open(f"{OUT_DIR}/{TAG}.json", "w") as f:
    json.dump(res, f, indent=2, ensure_ascii=False, default=str)
print(json.dumps({k: res.get(k) for k in ("model_id", "B1", "B2", "B3", "B4", "projected_hours", "stage_b_passed")}, indent=1))
archive = shutil.make_archive("/kaggle/working/screen", "zip", OUT_DIR)
print("Archive to download (Output panel):", archive, "| then stop the session, or restart it for the next candidate")'''

screen = [
    ("md", """# Screening of candidate model families (interactive session)

Feasibility screening of recent open code models before choosing the next model family of the study. The notebook runs
in an interactive session, without *Save Version*: stage A without GPU for every candidate, then stage B with GPU for
one candidate at a time.

**Inclusion rule, fixed before the screening (`docs/chronology.md`).** Every candidate of `CANDIDATES` that passes all
the feasibility checks of stages A and B is run in the study; none is chosen by its results. The success and
application rates printed by stage B are recorded but are not inclusion criteria. Only problems of the exploration half
are used; the confirmation half stays unread.

Feasibility checks:
- **A1** the configuration and the tokenizer load with the installed transformers, without remote code;
- **A2** permissive license, at most `MAX_PARAMS_B` billion parameters (16-bit weights on 2 x T4), context of at least
  `MIN_CONTEXT` tokens;
- **A3** the chat template renders the system and user messages of the protocol;
- **B1** the model loads in 16-bit on the two GPUs, with no part on the CPU;
- **B2** the longest possible long-file prompt fits in memory in a single pass;
- **B3** no degenerate answer (empty, or one token repeated), no reasoning block (`<think>`), and valid Python in at
  least half of the first whole-file answers on short files (a check that 16-bit inference works, not a criterion on
  search/replace);
- **B4** projected generation time at most `MAX_HOURS["short_run"]` hours for the short-file run (202 problems) and
  `MAX_HOURS["long_half"]` hours for one half of the 2,000-token level (50 problems). The projection is linear in the
  measured time per problem and only indicative.

**Kaggle settings.** Internet **on**. Stage A: accelerator **None**, so that no GPU quota is used. Stage B: accelerator
**GPU T4 x2**, `canitedit_long.jsonl` added as input (*Add Input*), one candidate per kernel (*Run > Restart* between two
candidates; the files of `/kaggle/working` stay). At the end, download `screen.zip` from the *Output* panel and **stop
the session**: an interactive session uses GPU quota as long as it runs, idle or not, and its files are lost when it
stops."""),
    ("code", '''# ---- Parameters ----
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")   # before importing torch
CANDIDATES = [             # fixed before the screening; every candidate that passes is run
    "JetBrains/Mellum2-12B-A2.5B-Instruct",
    "ByteDance-Seed/Seed-Coder-8B-Instruct",
    "ibm-granite/granite-4.1-8b",
]
STAGE = "A"                # "A": checks without GPU for every candidate; "B": checks with GPU for CANDIDATES[CANDIDATE]
CANDIDATE = 0
UPGRADE_TRANSFORMERS = False   # True if a candidate needs a newer transformers (the version is recorded)
BATCH_SIZE = 4             # halved automatically on out-of-memory
N_SHORT = 8                # short exploration problems per format (descriptive instructions)
N_LONG = 2                 # 2,000-token exploration problems per format
MAX_NEW_TOKENS = {"short": 2048, "whole": 4096, "sr": 2048}   # same limits as the study
MAX_PARAMS_B = 13.0
MIN_CONTEXT = 16384
LICENSES = {"mit", "apache-2.0", "bsd-3-clause"}
MAX_HOURS = {"short_run": 3.0, "long_half": 4.5}
TEST_TIMEOUT = 60
OUT_DIR = "/kaggle/working/screen"'''),
    ("code", '''!pip install -q z3-solver autograd flask coverage
if UPGRADE_TRANSFORMERS:
    import subprocess, sys
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers"], check=True)'''),
    ("code", "%%writefile editfmt.py\n" + SRC_E),
    ("code", "%%writefile longfiles.py\n" + SRC_L),
    ("code", '''import glob, importlib, json, shutil, time
import pandas as pd
import editfmt as E, longfiles as LF
importlib.reload(E); importlib.reload(LF)
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40)
os.makedirs(OUT_DIR, exist_ok=True)
EXCLUDED_SHORT = {"47_merge_sort", "55_bm25", "60_unique_number", "78_llm_inference"}   # exclusion rule of the study
EXCLUDED_LONG = EXCLUDED_SHORT | {"38_high_order"}
EXPLORATION = set(LF.SPLIT["exploration"])
problems = [p for p in E.load_canitedit() if p["style"] == "descriptive"
            and p["task_id"] in EXPLORATION and p["task_id"] not in EXCLUDED_SHORT]
found = glob.glob("/kaggle/input/**/canitedit_long.jsonl", recursive=True)
long_problems = ([p for p in LF.select_shard(LF.load_long(found[0], levels=[2000]), "exploration")
                  if p["task_id"] not in EXCLUDED_LONG] if found else [])
print(len(problems), "short and", len(long_problems), "long exploration problems"
      + ("" if found else " (canitedit_long.jsonl not added: needed for stage B)"))'''),
    ("md", "## Stage A: checks without GPU (every candidate)"),
    ("code", SCREEN_STAGE_A),
    ("md", "## Stage B: checks with GPU (one candidate)"),
    ("code", SCREEN_LOAD),
    ("code", SCREEN_MEMORY),
    ("code", SCREEN_RUNS),
    ("code", SCREEN_VERDICT),
]

# ---------------------------------------------------------------------------------------------------------------
# Check of the attention fix (same outputs with and without patch_sdpa_gqa, one prompt at a time)
# ---------------------------------------------------------------------------------------------------------------
ATTN_RUN = '''def run_condition(label, apply_patch):
    """Generate every check problem one prompt at a time and return the rows, the time and the peak memory."""
    if apply_patch:
        print("patch:", LF.patch_sdpa_gqa(torch))
    backend.cache = {}   # no reuse of generations between the two conditions
    for i in range(torch.cuda.device_count()):
        torch.cuda.reset_peak_memory_stats(i)
    t0, rows = time.time(), {}
    for fmt, subset in CHECK_SETS.items():
        r, _ = E.run_format(subset, fmt, backend, max_retries=1, max_new_tokens=MAX_NEW_TOKENS[fmt], test_timeout=TEST_TIMEOUT)
        rows[fmt] = LF.add_integrity(r, subset)
    peak = {f"cuda:{i}": round(torch.cuda.max_memory_allocated(i) / 2**30, 1) for i in range(torch.cuda.device_count())}
    print(f"{label}: {time.time() - t0:.0f} s, peak memory (GiB) {peak}")
    return rows, round(time.time() - t0), peak


without, t_without, peak_without = run_condition("without the fix", apply_patch=False)
with_fix, t_with, peak_with = run_condition("with the fix", apply_patch=True)'''

ATTN_COMPARE = '''def first_divergence(a, b):
    """Index of the first differing character of two answers, or None if they are identical."""
    if a == b:
        return None
    n = min(len(a), len(b))
    return next((i for i in range(n) if a[i] != b[i]), n)


report = []
for fmt in CHECK_SETS:
    for x, y in zip(without[fmt], with_fix[fmt]):
        ra, rb = x["attempts"][0]["raw"], y["attempts"][0]["raw"]
        report.append(dict(fmt=fmt, pid=x["pid"], identical=ra == rb, first_difference_at=first_divergence(ra, rb),
                           length=len(ra), same_application=x["applied_first"] == y["applied_first"],
                           same_strict_result=x["passed_strict"] == y["passed_strict"],
                           strict_without=x["passed_strict"], strict_with=y["passed_strict"]))
R = pd.DataFrame(report)
display(R)
summary = {"model": backend.settings, "identical_first_answers": int(R.identical.sum()), "answers": len(R),
           "same_strict_result": int(R.same_strict_result.sum()), "same_application": int(R.same_application.sum()),
           "seconds_without": t_without, "seconds_with": t_with, "peak_memory_without": peak_without,
           "peak_memory_with": peak_with, "environment": E.environment_info()}
print(json.dumps({k: v for k, v in summary.items() if k not in ("model", "environment")}, indent=1))
R.to_csv(f"{OUT_DIR}/attention_check.csv", index=False)
with open(f"{OUT_DIR}/attention_check.json", "w") as f:
    json.dump(summary, f, indent=2, default=str)
archive = shutil.make_archive("/kaggle/working/attention_check", "zip", OUT_DIR)
print("Archive to download (Output tab):", archive)'''

attention = [
    ("md", """# Check of the attention fix on Qwen2.5-Coder-14B (4-bit)

`longfiles.patch_sdpa_gqa` makes transformers repeat the key/value heads instead of asking PyTorch's attention for
grouped-query attention, which on T4 GPUs is only available in a kernel that materializes the full attention matrix.
The fix only matters for a prompt generated alone (no padding). It was checked on a small model only; this notebook
checks it on the 14B model used in the study.

The same problems are generated one prompt at a time (batch size 1), first without the fix, then with it, and the
answers are compared: identical first answers, position of the first difference, same applicability and same strict
result. Floating-point kernels differ between the two paths, so small late differences are possible; the check is that
they do not change the verdicts.

**Kaggle settings:** accelerator **GPU T4 x2**, Internet **on**, `canitedit_long.jsonl` added as input. About 30 to 40
minutes. Download `attention_check.zip` at the end."""),
    ("code", '''# ---- Parameters ----
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")   # before importing torch
MODEL_ID = "Qwen/Qwen2.5-Coder-14B-Instruct"
LOAD_4BIT = True
N_SR = 6                   # 2,000-token exploration problems in search/replace (short outputs)
N_WHOLE = 2                # 2,000-token exploration problems in whole-file rewriting (long outputs)
MAX_NEW_TOKENS = {"whole": 4096, "sr": 2048}   # same limits as the study
TEST_TIMEOUT = 60
OUT_DIR = "/kaggle/working/attention_check"'''),
    ("code", "!pip install -q z3-solver autograd flask coverage bitsandbytes"),
    ("code", "%%writefile editfmt.py\n" + SRC_E),
    ("code", "%%writefile longfiles.py\n" + SRC_L),
    ("code", '''import glob, importlib, json, shutil, time
import pandas as pd, torch
import editfmt as E, longfiles as LF
importlib.reload(E); importlib.reload(LF)
os.makedirs(OUT_DIR, exist_ok=True)
found = glob.glob("/kaggle/input/**/canitedit_long.jsonl", recursive=True)
assert found, "canitedit_long.jsonl not found: add it as a dataset (Add Input)."
long_problems = [p for p in LF.select_shard(LF.load_long(found[0], levels=[2000]), "exploration")
                 if p["task_id"] != "38_high_order"]
CHECK_SETS = {"sr": long_problems[:N_SR], "whole": long_problems[:N_WHOLE]}
print({k: len(v) for k, v in CHECK_SETS.items()}, "problems ;", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
t0 = time.time()
backend = LF.RobustBackend(MODEL_ID, batch_size=1, device_map="auto", load_4bit=LOAD_4BIT, cache_path=None)
print(f"model loaded in {time.time() - t0:.0f} s", backend.settings)'''),
    ("code", ATTN_RUN),
    ("code", ATTN_COMPARE),
]

# ---------------------------------------------------------------------------------------------------------------
# Real files: Aider's refactoring benchmark (28 tasks, files of 1,000 to 4,500 tokens)
# ---------------------------------------------------------------------------------------------------------------
real = [
    ("md", """# Real files: whole-file rewriting versus search/replace on Aider's refactoring benchmark

Same protocol as the CanItEdit notebooks (module `editfmt`, same prompts, same applicator, same retries), applied to
real source files from popular Python projects (`aider_refactor.jsonl`, built by `scripts/build_refactor.py` from
Aider's refactoring benchmark: the 28 tasks whose file has at most 16,000 characters). Each task asks to move a method
out of its class as a top-level function and to update its calls.

**Success criteria.** The benchmark's check (static: the file parses, the function is at the top level with about the
size of the method, the class is smaller by about that size) is recorded as `passed_tests_only`. **Main criterion:
`passed_strict`** = check passed **and** every line of the original file outside the method and not mentioning its
name still present (`intact`). The programs are not executed: the files import their original projects.

Output archive: `real_<model>-<precision>.zip`.

**Before running:**
1. *Add Input > Upload* the file `aider_refactor.jsonl` (a Kaggle dataset with this single file).
2. Accelerator **GPU T4 x2**, Internet **on**.
3. *Save Version > Save & Run All*.

**Memory:** right after the model is loaded, a one-minute check processes the longest first-attempt prompt with the
maximum whole-file output in a single pass; if it fails, the run stops at once. A prompt that would still not fit
(for instance a long retry) is recorded as a failure (`finish = "oom"`) without stopping the run.

""" + RESUME_MD),
    ("code", """# ---- Parameters ----
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")   # before importing torch
MODEL_ID = "Qwen/Qwen2.5-Coder-14B-Instruct"
LOAD_4BIT = True           # True for the 14B model (the only way to fit it on 2 x T4)
MODEL_REVISION = None
BATCH_SIZE = 4             # halved automatically on out-of-memory
MAX_RETRIES = 1
MAX_NEW_TOKENS = {"whole": 6144, "sr": 2048}   # whole: the longest file has about 4,500 tokens; a truncated output fails
APPLY_MODE = "lenient"
SMOKE_N = 2
RUN_FULL = True
EXPECT_CACHE = False       # True to resume an interrupted run (stops at once if no gen_cache*.jsonl is an input)
OUT_DIR = "/kaggle/working/real"
EXPECTED_SHA256 = \"""" + REAL_SHA + """\""""),
    ("code", "!pip install -q bitsandbytes"),
    ("code", "%%writefile editfmt.py\n" + SRC_E),
    ("code", "%%writefile longfiles.py\n" + SRC_L),
    ("code", "%%writefile refactorfiles.py\n" + SRC_R),
    ("code", """import glob, hashlib, importlib, json, time
import pandas as pd
import editfmt as E, longfiles as LF, refactorfiles as RF
importlib.reload(E); importlib.reload(LF); importlib.reload(RF)
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40)
os.makedirs(OUT_DIR, exist_ok=True)

found = glob.glob("/kaggle/input/**/aider_refactor.jsonl", recursive=True)
assert found, "aider_refactor.jsonl not found: add it as a dataset (Add Input)."
DATA_PATH = found[0]
sha = hashlib.sha256(open(DATA_PATH, "rb").read()).hexdigest()
print(DATA_PATH, "| sha256", sha[:16], "OK" if sha == EXPECTED_SHA256 else "DIFFERENT FROM THE EXPECTED VERSION")
assert sha == EXPECTED_SHA256, "aider_refactor.jsonl differs from the expected version: add only the intended dataset as input."
problems = RF.load_refactor(DATA_PATH)
TAG = "real_" + MODEL_ID.split("/")[-1].lower().replace("-instruct", "") + ("-4bit" if LOAD_4BIT else "-16bit")
print(len(problems), "problems | file tag:", TAG)
""" + CACHE_CELL_TAIL),
    ("md", """## Checks without GPU

1. Reference blocks -> reference solution, exactly.
2. The benchmark's check accepts every reference and rejects every original file; integrity holds for both.
3. End to end with the "oracle model": `passed_strict` = 1.000 expected for both formats."""),
    ("code", """ok_gold = sum(E.apply_sr(p["before"], E.gold_sr_blocks(p["before"], p["after"]), "strict")[0]
              == E.from_lines(E.to_lines(p["after"])) for p in problems)
print(f"1. reference blocks -> solution: {ok_gold}/{len(problems)}")
ok_after = sum(RF.check_refactor(p["after"], p)[0] for p in problems)
ok_before = sum(RF.check_refactor(p["before"], p)[0] for p in problems)
ok_int = sum(RF.surrounding_intact(p["after"], p) and RF.surrounding_intact(p["before"], p) for p in problems)
print(f"2. check: references {ok_after}/{len(problems)} accepted, original files {ok_before} accepted (0 expected) ; integrity {ok_int}/{len(problems)}")
ob = E.OracleBackend(problems)
for fmt in E.FORMATS:
    r, _ = RF.run_format_static(problems, fmt, ob, max_new_tokens=MAX_NEW_TOKENS[fmt], log=lambda *a: None)
    r = RF.add_checks(r, problems)
    print(f"3. oracle {fmt}: passed_strict = {sum(x['passed_strict'] for x in r) / len(r):.3f} on {len(r)} problems")
assert ok_gold == ok_after == ok_int == len(problems) and ok_before == 0"""),
    ("md", "## Model and task features"),
    ("code", DEVICE_CELL + """

feats = {p["pid"]: E.task_features(p, backend.count_tokens) for p in problems}
F = pd.DataFrame(feats.values())
F.to_csv(f"{OUT_DIR}/features_real.csv", index=False)
print(F[["before_tokens", "gold_changed_lines", "gold_sr_tokens", "gold_whole_tokens"]].describe(percentiles=[.5]).round(0).T)
assert F.gold_whole_tokens.max() < MAX_NEW_TOKENS["whole"], "a whole-file reference does not fit in the output limit\""""),
    ("md", """## Memory check (about 1 min)

A single prompt made of the longest first-attempt prompt plus the maximum whole-file output, processed in one pass. If
the check fails, the run stops here."""),
    ("code", """n_max = int(F.before_tokens.max()) + MAX_NEW_TOKENS["whole"] + 1200
base = max((p["before"] for p in problems), key=len)
ids = backend.tok(base * (n_max // max(backend.count_tokens(base), 1) + 2), add_special_tokens=False)["input_ids"][:n_max]
probe = backend.tok.decode(ids)
for i in range(torch.cuda.device_count()):
    torch.cuda.reset_peak_memory_stats(i)
t0, oom = time.time(), False
try:
    backend._gen_batch([probe], 1)
except torch.cuda.OutOfMemoryError:
    oom = True
backend._free()
peak = {f"cuda:{i}": round(torch.cuda.max_memory_allocated(i) / 2**30, 1) for i in range(torch.cuda.device_count())}
total = {f"cuda:{i}": round(torch.cuda.get_device_properties(i).total_memory / 2**30, 1) for i in range(torch.cuda.device_count())}
print(f"prompt of {len(ids)} tokens processed in {time.time() - t0:.0f} s ; peak memory (GiB): {peak} of {total}")
assert not oom, "Memory check failed: reduce BATCH_SIZE or use LOAD_4BIT = True.\""""),
    ("md", "## Smoke test (to inspect)"),
    ("code", """smoke = problems[:SMOKE_N]   # smoke generations are cached and reused by the full run
for fmt in E.FORMATS:
    r, m = RF.run_format_static(smoke, fmt, backend, max_retries=MAX_RETRIES, max_new_tokens=MAX_NEW_TOKENS[fmt], apply_mode=APPLY_MODE)
    r = RF.add_checks(r, smoke)
    E.save_jsonl(f"{OUT_DIR}/smoke_{TAG}_{fmt}.jsonl", r)
    for x in r:
        raw = x["attempts"][0]["raw"]
        print(f"----- {fmt} | {x['pid']} | check: {x['check_reason']} | intact: {x['intact']} (lost lines {x['lost_lines']}) | first error: {x['first_error']} | {x['output_tokens']} output tokens")
        print(raw[:300] + ("\\n[...]\\n" + raw[-200:] if len(raw) > 600 else ""))
    print(f"--> {fmt}: {sum(x['passed_strict'] for x in r)}/{len(r)} passed (strict), {m['generation_seconds']} s\\n")"""),
    ("md", "## Full run\n\nThe logs are written after each format. Main criterion: `passed_strict`."),
    ("code", """assert RUN_FULL, "RUN_FULL = False: stopped after the smoke test"
all_rows, metas = [], {}
for fmt in E.FORMATS:
    rows, meta = RF.run_format_static(problems, fmt, backend, max_retries=MAX_RETRIES,
                                      max_new_tokens=MAX_NEW_TOKENS[fmt], apply_mode=APPLY_MODE)
    rows = RF.add_checks(rows, problems)
    E.save_jsonl(f"{OUT_DIR}/{TAG}_{fmt}.jsonl", rows)
    all_rows += rows
    metas[fmt] = meta

config = {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "model": backend.settings, "dataset_sha256": sha,
          "refactorfiles": RF.__version__, "longfiles": LF.__version__,
          "generations_from_cache": backend.cache_hits, "final_batch_size": backend.batch_size,
          "sdpa_gqa_patch": SDPA_PATCH, "single_prompt_oom_failures": getattr(backend, "oom_count", 0),
          "n_problems": len(problems),
          "settings": {"max_retries": MAX_RETRIES, "max_new_tokens": MAX_NEW_TOKENS, "apply_mode": APPLY_MODE,
                       "main_metric": "passed_strict = refactoring check passed and untouched lines intact"},
          "runs": metas, "environment": E.environment_info()}
with open(f"{OUT_DIR}/{TAG}_config.json", "w") as f:
    json.dump(config, f, indent=2, ensure_ascii=False)
print(json.dumps(metas, indent=1))
print("prompts recorded as failures for lack of memory:", getattr(backend, "oom_count", 0))"""),
    ("md", "## Summary"),
    ("code", """D = pd.DataFrame([{k: x[k] for k in ("pid", "fmt", "passed_strict", "passed_tests_only", "intact", "lost_lines",
                                       "applied", "input_tokens", "output_tokens", "total_tokens")} for x in all_rows])
summ = D.groupby("fmt").agg(n=("pid", "size"), strict_success=("passed_strict", "mean"), check_only=("passed_tests_only", "mean"),
                            intact=("intact", "mean"), applied=("applied", "mean"), input_tokens=("input_tokens", "mean"),
                            output_tokens=("output_tokens", "mean"), solved=("passed_strict", "sum"), sum_tokens=("total_tokens", "sum"))
summ["tokens_per_solved_task"] = summ.sum_tokens / summ.solved.clip(lower=1)
summ = summ.drop(columns=["sum_tokens"]).round(3); summ.to_csv(f"{OUT_DIR}/{TAG}_summary.csv"); display(summ)
display(E.error_table(all_rows))
W = {x["pid"]: x for x in all_rows if x["fmt"] == "whole"}; S = {x["pid"]: x for x in all_rows if x["fmt"] == "sr"}
b = sum(W[p]["intact"] and not S[p]["intact"] for p in W); c = sum(S[p]["intact"] and not W[p]["intact"] for p in W)
print(f"surrounding code intact: whole {sum(W[p]['intact'] for p in W)}/{len(W)}, search/replace {sum(S[p]['intact'] for p in S)}/{len(S)}"
      f" (whole only {b}, search/replace only {c})")
print("whole-file answers losing at least 10 lines:", sum((W[p]["lost_lines"] or 0) >= RF.DELETION_LINES for p in W))"""),
    ("code", """import shutil
archive = shutil.make_archive(f"/kaggle/working/{TAG}", "zip", OUT_DIR)
print("Archive to download (Output tab):", archive)"""),
]

os.makedirs(os.path.join(ROOT, "notebooks"), exist_ok=True)
for name, cells in (("short_files", short), ("long_files", long), ("screen_models", screen), ("attention_check", attention),
                    ("real_files", real)):
    path = os.path.join(ROOT, "notebooks", f"{name}.ipynb")
    nbf.write(notebook(cells), path)
    print("written:", path, "|", len(cells), "cells")
