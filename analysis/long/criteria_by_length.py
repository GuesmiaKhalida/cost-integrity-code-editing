"""Long files: success, cost and short-to-long transitions under the three success criteria.

For every long-file run, reports success of each format under the test-only, tolerant and strict criteria, the
cost per solved task of search/replace relative to the whole file under each criterion and price scenario, and
the paired transitions of the same tasks from the short file to the long file. Transitions are computed with the
test-only criterion at both lengths (same criterion) and with the strict criterion on the long file. The
2,000-token runs of the 7B and 14B models are also pooled over both halves. Writes
``outputs/criteria_by_length.csv``.
"""
import os as _os
ROOT = _os.environ.get("EDITPLAN_ROOT") or _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys, re, collections
sys.path[:0] = [ROOT + "/src", ROOT + "/analysis/offline"]
import numpy as np, pandas as pd, editfmt as E, longfiles as LF
from common import load_dir
from math import comb

MODELS = ("qwen2.5-coder-14b-4bit", "qwen2.5-coder-7b-16bit", "deepseek-coder-6.7b-16bit",
          "granite-4.1-8b-16bit", "seed-coder-8b-16bit", "mellum2-12b-a2.5b-16bit")
SC = {"w1": dict(w=1), "w5": dict(w=5), "w5 cache": dict(w=5, cache=0.1)}
PR = {p["pid"]: p for L in (1000, 2000) for p in LF.load_long(ROOT + "/data/canitedit_long.jsonl", levels=[L])}
nw = lambda c: [re.sub(r"\s+", "", l) for l in (c or "").replace("\r\n", "\n").split("\n") if l.strip()]
rng = np.random.default_rng(0)


def mcn(b, c):
    """Exact two-sided McNemar p-value."""
    n = b + c
    return 1.0 if n == 0 else min(1, 2 * sum(comb(n, k) for k in range(0, min(b, c) + 1)) / 2 ** n)


def lost(r, pid):
    """Lines of surrounding code missing from the final program of an answer."""
    out = collections.Counter(nw(r["final_code"]))
    need = collections.Counter(l for pc in PR[pid]["padding"] for l in nw(pc))
    return sum(max(0, k - out[l]) for l, k in need.items())


CRIT = {"tests": lambda r, p: bool(r["passed_tests_only"]),
        "tolerant": lambda r, p: bool(r["final_code"] is not None and r["passed_tests_only"] and r["_lost"] == 0),
        "strict": lambda r, p: bool(r["passed_strict"])}


def prefix(X, F):
    """Median number of input tokens of the static prompt prefix."""
    return float(np.median([X[p]["attempts"][0]["input_tokens"] - F.loc[p, "before_tokens"] - F.loc[p, "instr_tokens"] for p in X]))


def cost(atts, s, w=1, cache=None):
    """Cost of the attempts of one problem; with ``cache``, the static prefix of the first attempt is discounted."""
    return sum((a["input_tokens"] - (1 - cache) * s if (cache is not None and i == 0) else a["input_tokens"]) + w * a["output_tokens"]
               for i, a in enumerate(atts))


def load_run(model, level, half):
    """Whole and search/replace rows of one long-file run, with the static prefix of each format."""
    d = f"{ROOT}/results/long/{model}_L{level}_{half}"
    if not _os.path.isdir(d):
        return None
    tag = "long_" + _os.path.basename(d)
    W = {r["pid"]: r for r in E.load_jsonl(f"{d}/{tag}_whole.jsonl")}
    S = {r["pid"]: r for r in E.load_jsonl(f"{d}/{tag}_sr.jsonl")}
    F = pd.read_csv(f"{d}/features_long.csv").set_index("pid")
    st = {"whole": prefix(W, F), "sr": prefix(S, F)}
    for fmt, X in (("whole", W), ("sr", S)):
        for p, r in X.items():
            r["_lost"] = lost(r, p)
            r["_cost"] = {k: cost(r["attempts"], st[fmt], **kw) for k, kw in SC.items()}
    return W, S


def tpr(X, ps, ok, sc="w1"):
    """Cost per solved task of one format over problems ``ps`` under success function ``ok`` and price scenario ``sc``."""
    solved = sum(ok(X[p], p) for p in ps)
    return sum(X[p]["_cost"][sc] for p in ps) / solved if solved else float("nan")


def ratio_ci(W, S, ps, ok, n=2000):
    """Cost-per-solved-task ratio search/replace / whole at w = 1, with a 95% bootstrap interval over tasks."""
    f = lambda q: tpr(S, q, ok) / tpr(W, q, ok)
    v = [f([ps[i] for i in rng.choice(len(ps), len(ps))]) for _ in range(n)]
    v = [x for x in v if np.isfinite(x)]
    return f(ps), (np.percentile(v, 2.5), np.percentile(v, 97.5)) if v else (float("nan"), float("nan"))


def report(label, W, S, short):
    """Print and return the rows of one run (or one pooled set of runs)."""
    W1, S1 = short
    P = sorted(W)
    rows = []
    print(f"=== {label} ({len(P)} tasks)")
    for c, ok in CRIT.items():
        sw, ss = np.mean([ok(W[p], p) for p in P]), np.mean([ok(S[p], p) for p in P])
        r1, (lo, hi) = ratio_ci(W, S, P, ok)
        r5 = tpr(S, P, ok, "w5") / tpr(W, P, ok, "w5")
        r5c = tpr(S, P, ok, "w5 cache") / tpr(W, P, ok, "w5 cache")
        print(f"  {c:8s} success whole {sw:.2f} sr {ss:.2f} | cost sr/whole w1 x{r1:.2f} [{lo:.2f} ; {hi:.2f}], w5 x{r5:.2f}, w5 cache x{r5c:.2f}")
        rows.append(dict(run=label, criterion=c, success_whole=sw, success_sr=ss, ratio_w1=r1, ratio_w1_lo=lo, ratio_w1_hi=hi, ratio_w5=r5, ratio_w5_cache=r5c))
    for c in ("tests", "strict"):
        for nm, Xl, Xs in (("whole", W, W1), ("sr", S, S1)):
            pairs = [(bool(Xs[p.split("@")[0] + "::descriptive"]["passed"]), CRIT[c](Xl[p], p)) for p in P]
            b = sum(a and not z for a, z in pairs)
            g = sum(z and not a for a, z in pairs)
            print(f"  short -> long, long judged by {c:6s}: {nm:5s} correct->wrong {b:2d}, wrong->correct {g:2d}, McNemar p = {mcn(b, g):.4f}")
            rows.append(dict(run=label, criterion=f"transition_{c}_{nm}", lost=b, gained=g, p=mcn(b, g)))
    return rows


rows = []
for model in MODELS:
    W1, S1, _ = load_dir(f"{ROOT}/results/short/{model}")
    for level in (1000, 2000):
        pooled = None
        for half in ("exploration", "confirmation"):
            run = load_run(model, level, half)
            if run is None:
                continue
            W, S = run
            rows += report(f"{model} L{level} {half}", W, S, (W1, S1))
            if pooled is None:
                pooled = (dict(W), dict(S))
            else:
                pooled[0].update(W); pooled[1].update(S)
                rows += report(f"{model} L{level} pooled", pooled[0], pooled[1], (W1, S1))
pd.DataFrame(rows).to_csv(ROOT + "/outputs/criteria_by_length.csv", index=False)
