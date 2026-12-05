"""Shared helpers of the planner analyses: items of a model at several file lengths, costs, plans and calibration.

An item is one task at one file length (the short CanItEdit file with its descriptive instruction, or the same
task embedded in about 1,000 or 2,000 tokens of code). Each item carries the logged whole-file and search/replace
results, the static prompt prefix of each format and the features known before generation. A plan maps an item
to a format and is evaluated by its cost per solved task and its success rate. Imported by
``calibration_procedure.py``, ``cost_model_threshold.py`` and ``learned_router.py``.
"""
import os as _os
ROOT = _os.environ.get("EDITPLAN_ROOT") or _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys, json
sys.path[:0] = [ROOT + "/src", ROOT + "/analysis/offline"]
import numpy as np, pandas as pd, editfmt as E
from common import load_dir

MARGIN = 0.05      # largest loss of success rate accepted, as a fraction (5 points)
MAX_RATIO = 0.8    # largest cost ratio, search/replace over rewriting, for a length level to favour search/replace
SCENARIOS = {"w1": dict(w=1), "w5": dict(w=5), "w5 cache": dict(w=5, cache=0.1)}
GRID = [0, 250, 500, 750, 1000, 1250, 1500, 1750, 2000, 2250, 2500, 2750, 3000, float("inf")]
FEATURES = ["log_length", "instr_tokens", "n_defs", "instr_named_defs"]

# Logged runs of each model: short-file directory and long-file levels available in each half.
MODELS = {
    "14B": dict(short="qwen2.5-coder-14b-4bit", long="qwen2.5-coder-14b-4bit",
                levels={"exploration": (1000, 2000), "confirmation": (1000, 2000)}),
    "7B": dict(short="qwen2.5-coder-7b-16bit", long="qwen2.5-coder-7b-16bit",
               levels={"exploration": (2000,), "confirmation": (2000,)}),
    "DeepSeek-6.7B": dict(short="deepseek-coder-6.7b-16bit", long="deepseek-coder-6.7b-16bit",
                          levels={"exploration": (2000,), "confirmation": (2000,)}),
    "Granite-8B": dict(short="granite-4.1-8b-16bit", long="granite-4.1-8b-16bit",
                       levels={"exploration": (2000,), "confirmation": (2000,)}),
    "Seed-Coder-8B": dict(short="seed-coder-8b-16bit", long="seed-coder-8b-16bit",
                          levels={"exploration": (2000,), "confirmation": (2000,)}),
    "Mellum2-12B": dict(short="mellum2-12b-a2.5b-16bit", long="mellum2-12b-a2.5b-16bit",
                        levels={"exploration": (2000,), "confirmation": (2000,)}),
}


def prefix(X, F):
    """Median number of input tokens of the static prompt prefix (instructions and example) of a run."""
    return float(np.median([X[p]["attempts"][0]["input_tokens"] - F.loc[p, "before_tokens"] - F.loc[p, "instr_tokens"] for p in X]))


def cost(atts, s, w=1, cache=None):
    """Cost of a list of attempts: input + w * output; with ``cache``, the static prefix ``s`` of the first
    attempt is charged at the fraction ``cache`` of its price."""
    return sum((a["input_tokens"] - (1 - cache) * s if (cache is not None and i == 0) else a["input_tokens"]) + w * a["output_tokens"]
               for i, a in enumerate(atts))


def _item(task, kind, L, wr, sr, st, long, F, p):
    return dict(task=task, kind=kind, L=float(L), w=wr, s=sr, st=st, long=long,
                log_length=float(np.log(L)), instr_tokens=float(F.loc[p, "instr_tokens"]),
                n_defs=float(F.loc[p, "n_defs"]), instr_named_defs=float(F.loc[p, "instr_named_defs"]))


def load_items(model, half, levels=None):
    """Items of one model in one half: the long-file levels (default: all levels logged for that half) plus the
    short file of every task present at those levels (all tasks of the half when no level is requested)."""
    cfg = MODELS[model]
    levels = cfg["levels"][half] if levels is None else levels
    W1, S1, F1 = load_dir(f"{ROOT}/results/short/{cfg['short']}")
    st1 = {"whole": prefix(W1, F1), "sr": prefix(S1, F1)}
    items = []
    for L in levels:
        d = f"{ROOT}/results/long/{cfg['long']}_L{L}_{half}"
        tag = "long_" + _os.path.basename(d)
        W = {r["pid"]: r for r in E.load_jsonl(f"{d}/{tag}_whole.jsonl")}
        S = {r["pid"]: r for r in E.load_jsonl(f"{d}/{tag}_sr.jsonl")}
        F = pd.read_csv(f"{d}/features_long.csv").set_index("pid")
        st = {"whole": prefix(W, F), "sr": prefix(S, F)}
        for p in W:
            items.append(_item(p.split("@")[0], f"L{L}", F.loc[p, "before_tokens"], W[p], S[p], st, True, F, p))
    tasks = sorted({i["task"] for i in items}) if items else sorted(json.load(open(ROOT + "/data/split.json"))[half])
    for t in tasks:
        p = t + "::descriptive"
        items.append(_item(t, "short", F1.loc[p, "before_tokens"], W1[p], S1[p], st1, False, F1, p))
    return items


def ok(it, r, crit):
    """Success of one answer: the tests on short files; the strict or the test-only criterion on long files."""
    if not it["long"]:
        return bool(r["passed"])
    return bool(r["passed_tests_only"] if crit == "tests" else r["passed_strict"])


def run(it, use_sr, fallback, crit, **kw):
    """(cost, success) of one item when the format is chosen in advance. With ``fallback``, a search/replace
    answer whose first attempt cannot be applied is replaced by the logged whole-file rewrite (no retry)."""
    if not use_sr:
        return cost(it["w"]["attempts"], it["st"]["whole"], **kw), ok(it, it["w"], crit)
    s = it["s"]
    if not fallback:
        return cost(s["attempts"], it["st"]["sr"], **kw), ok(it, s, crit)
    c0 = cost(s["attempts"][:1], it["st"]["sr"], **kw)
    if s["applied_first"]:
        return c0, ok(it, s, crit)
    return c0 + cost(it["w"]["attempts"], it["st"]["whole"], **kw), ok(it, it["w"], crit)


def evaluate(items, choose, fallback=False, crit="strict", **kw):
    """(cost per solved task, success rate) of a plan; ``choose(item)`` returns True for search/replace."""
    r = [run(i, bool(choose(i)), fallback, crit, **kw) for i in items]
    s = sum(x for _, x in r)
    return sum(c for c, _ in r) / max(1, s), s / max(1, len(r))


def threshold_plan(tau):
    """The length-threshold plan: search/replace when the file has at least ``tau`` tokens."""
    return lambda it: it["L"] >= tau


def oracle_choice(it, fallback=False, crit="strict", **kw):
    """Best format of one item in hindsight: the correct one, the cheaper one if both or neither are correct."""
    cw, ow = run(it, False, fallback, crit, **kw)
    cs, os_ = run(it, True, fallback, crit, **kw)
    return (-os_, cs) < (-ow, cw)


def calibrate_levels(items, fallback=False, crit="strict", margin=MARGIN, max_ratio=MAX_RATIO, grid=GRID, **kw):
    """Calibration step of the planner on exploration items, by length level.

    A length level (short files, about 1,000 tokens, about 2,000 tokens) favours search/replace when, on that
    level, its cost per solved task is at most ``max_ratio`` times that of rewriting and its success rate is at
    most ``margin`` below. The threshold is placed below the shortest level from which every longer level favours
    search/replace: it is the smallest grid value above every file of the shorter levels (0 if every level
    favours search/replace, never if the longest level does not). Return the threshold and the per-level table.
    """
    levels = sorted({i["kind"] for i in items}, key=lambda k: np.median([i["L"] for i in items if i["kind"] == k]))
    table = []
    for k in levels:
        sub = [i for i in items if i["kind"] == k]
        cw, sw = evaluate(sub, lambda i: False, fallback, crit, **kw)
        cs, ss = evaluate(sub, lambda i: True, fallback, crit, **kw)
        table.append(dict(level=k, ratio=cs / cw, diff=ss - sw, favours=cs / cw <= max_ratio and ss - sw >= -margin - 1e-12))
    first = len(levels)
    while first > 0 and table[first - 1]["favours"]:
        first -= 1
    if first == len(levels):
        return float("inf"), table
    if first == 0:
        return 0.0, table
    below = max(i["L"] for i in items if i["kind"] in levels[:first])
    return min(g for g in grid if g > below), table


def calibrate_sweep(items, fallback=False, crit="strict", margin=MARGIN, grid=GRID, **kw):
    """Fine-grained calibration on exploration items (sensitivity analysis).

    For each candidate threshold, compute the cost per solved task and the success rate of the threshold plan.
    A threshold is admissible when its success rate is at most ``margin`` below that of always rewriting.
    Return the admissible threshold of lowest cost per solved task (the smallest one in case of a tie), the set of
    thresholds tied with it (the plateau), the table of all candidates and the success rate of always rewriting.
    """
    base_cost, base_succ = evaluate(items, lambda i: False, fallback, crit, **kw)
    table = []
    for tau in grid:
        c, s = evaluate(items, threshold_plan(tau), fallback, crit, **kw)
        table.append(dict(tau=tau, ratio=c / base_cost, success=s, admissible=s >= base_succ - margin - 1e-12,
                          routed=sum(i["L"] >= tau for i in items)))
    adm = [r for r in table if r["admissible"]]
    best = min(r["ratio"] for r in adm)
    plateau = [r["tau"] for r in adm if abs(r["ratio"] - best) < 1e-9]
    return min(plateau), plateau, table, base_succ


def by_task(items):
    """Items grouped by task (the resampling unit of the bootstrap)."""
    out = {}
    for i in items:
        out.setdefault(i["task"], []).append(i)
    return out


def boot_samples(items, n=4000, seed=0):
    """Bootstrap resamples of the items, drawn by task."""
    g = by_task(items)
    tasks = sorted(g)
    rng = np.random.default_rng(seed)
    return [[i for k in rng.choice(len(tasks), len(tasks)) for i in g[tasks[k]]] for _ in range(n)]


def fmt_tau(t):
    """Threshold for printing."""
    return "never" if t == float("inf") else f"{t:.0f}"
