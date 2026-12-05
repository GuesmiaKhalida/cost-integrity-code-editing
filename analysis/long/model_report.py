"""Report of one long-file run.

usage: python3 analysis/long/model_report.py <run directory>
example: python3 analysis/long/model_report.py results/long/qwen2.5-coder-7b-16bit_L2000_confirmation

The run directory must be named <model>_L<level>_<half>, optionally followed by _<variant> (e.g. _batch4);
its files are long_<directory name>_{whole,sr}.jsonl and features_long.csv. The short-file run of the same
model (results/short/<model>) is used for the short -> long comparison. Reports strict, tolerant and test-only
success, integrity, cost ratios under three price scenarios, damage classes, the cascade without retry, retries
and short -> long transitions.
"""
import os as _os
ROOT = _os.environ.get("EDITPLAN_ROOT") or _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys, re, json, collections
sys.path[:0] = [ROOT + "/src", ROOT + "/analysis/offline"]
import numpy as np, pandas as pd, editfmt as E, longfiles as LF
from common import load_dir
from math import comb
D = sys.argv[1].rstrip("/")
TAG = "long_" + _os.path.basename(D)
m = re.search(r"_L(\d+)_(exploration|confirmation)(?:_.+)?$", TAG)   # optional suffix: variant of a repeated run
LEVEL, SHARD = int(m.group(1)), m.group(2)
rng = np.random.default_rng(0)
W = {r["pid"]: r for r in E.load_jsonl(f"{D}/{TAG}_whole.jsonl")}; S = {r["pid"]: r for r in E.load_jsonl(f"{D}/{TAG}_sr.jsonl")}
F = pd.read_csv(f"{D}/features_long.csv").set_index("pid")
DATA = ROOT + ("/data/canitedit_long_L500.jsonl" if LEVEL == 500 else "/data/canitedit_long.jsonl")   # the 500-token level has its own file
PR = {p["pid"]: p for p in LF.select_shard(LF.load_long(DATA, levels=[LEVEL]), SHARD)}
P = sorted(W); assert set(P) == set(S) == set(PR)
st = {f: float(np.median([X[p]["attempts"][0]["input_tokens"] - F.loc[p, "before_tokens"] - F.loc[p, "instr_tokens"] for p in P])) for f, X in (("whole", W), ("sr", S))}
W1, S1, F1 = load_dir(ROOT + "/results/short/" + re.sub(r"_L\d+_.*$", "", _os.path.basename(D)))
st1 = {f: float(np.median([X[p]["attempts"][0]["input_tokens"] - F1.loc[p, "before_tokens"] - F1.loc[p, "instr_tokens"] for p in X])) for f, X in (("whole", W1), ("sr", S1))}
ca = lambda atts, s, w=1, cache=None: sum((a["input_tokens"] - (1 - cache) * s if (cache is not None and i == 0) else a["input_tokens"]) + w * a["output_tokens"] for i, a in enumerate(atts))
SC = {"w1": dict(w=1), "w5": dict(w=5), "w5 cache": dict(w=5, cache=0.1)}
def mcn(b, c):
    """Exact two-sided McNemar p-value."""
    n = b + c; return 1.0 if n == 0 else min(1, 2 * sum(comb(n, k) for k in range(0, min(b, c) + 1)) / 2 ** n)
def tpr(X, f, ps, **kw):
    """Cost per solved task under the strict criterion; not defined (nan) when no task is solved."""
    solved = sum(X[p]["passed_strict"] for p in ps)
    return sum(ca(X[p]["attempts"], st[f], **kw) for p in ps) / solved if solved else float("nan")
ratio_txt = lambda r: "not defined" if r != r else f"x{r:.2f}"
def boot(fn, n=4000):
    """95% interval of ``fn`` by resampling tasks."""
    v = [fn([P[i] for i in rng.choice(len(P), len(P))]) for _ in range(n)]; return np.percentile(v, [2.5, 97.5])
nw = lambda c: [re.sub(r"\s+", "", l) for l in (c or "").replace("\r\n", "\n").split("\n") if l.strip()]
def lost(p, X):
    """Lines of surrounding code lost by an answer."""
    out = collections.Counter(nw(X[p]["final_code"])); need = collections.Counter(l for pc in PR[p]["padding"] for l in nw(pc))
    return sum(max(0, k - out[l]) for l, k in need.items())
tol = lambda X, p: int(X[p]["final_code"] is not None and X[p]["passed_tests_only"] and lost(p, X) == 0)
print(f"=== {TAG}")
for nm, X in (("whole", W), ("sr", S)):
    print(f"  {nm:8s} strict {np.mean([X[p]['passed_strict'] for p in P]):.2f} | tolerant {np.mean([tol(X, p) for p in P]):.2f} | tests {np.mean([X[p]['passed_tests_only'] for p in P]):.2f}"
          f" | intact {np.mean([X[p]['intact'] for p in P]):.2f} | applied {np.mean([X[p]['applied'] for p in P]):.2f} | output {np.mean([X[p]['output_tokens'] for p in P]):.0f}")
for lab, f in (("strict", lambda X, p: X[p]["passed_strict"]), ("tolerant", tol), ("tests", lambda X, p: X[p]["passed_tests_only"])):
    dd = lambda ps: np.mean([f(S, p) - f(W, p) for p in ps]); lo, hi = boot(dd)
    b = sum(f(W, p) and not f(S, p) for p in P); c = sum(f(S, p) and not f(W, p) for p in P)
    print(f"  difference {lab:8s} sr - whole {dd(P) * 100:+.0f} points [{lo * 100:+.0f} ; {hi * 100:+.0f}] ; McNemar {b} / {c}, p = {mcn(b, c):.3f}")
for nm, kw in SC.items():
    r = lambda ps: tpr(S, "sr", ps, **kw) / tpr(W, "whole", ps, **kw)
    if r(P) != r(P):
        print(f"  cost sr / whole ({nm}): not defined (no strict success in one format)")
        continue
    lo, hi = boot(r)
    print(f"  cost sr / whole ({nm}): x{r(P):.2f} [{lo:.2f} ; {hi:.2f}]")
b = sum(W[p]["intact"] and not S[p]["intact"] for p in P); c = sum(S[p]["intact"] and not W[p]["intact"] for p in P)
ap = [p for p in P if S[p]["final_code"] is not None]
b2 = sum(W[p]["intact"] and not S[p]["intact"] for p in ap); c2 = sum(S[p]["intact"] and not W[p]["intact"] for p in ap)
print(f"  integrity: whole only intact {b}, sr only {c}, p = {mcn(b, c):.4f} | sr applied ({len(ap)}): {b2} / {c2}, p = {mcn(b2, c2):.4f}")
def kind(p, X):
    """Integrity class of an answer."""
    if X[p]["final_code"] is None: return "not applied"
    if X[p]["intact"]: return "intact"
    n = lost(p, X); return "deletion" if n >= 10 else ("change" if n > 0 else "form/order")
for nm, X in (("whole", W), ("sr", S)):
    c = collections.Counter(kind(p, X) for p in P)
    real = [p for p in P if kind(p, X) in ("deletion", "change")]
    print(f"  {nm:8s} {dict(c)} | actual damage {len(real)}, of which passing the tests {sum(X[p]['passed_tests_only'] for p in real)}")
for nm, kw in SC.items():
    cost = 0; ok_ = 0
    for p in P:
        a0 = S[p]["attempts"][0]; cost += ca([a0], st["sr"], **kw)
        if a0["ok"]: ok_ += int(S[p]["passed_strict"]) if S[p]["n_attempts"] == 1 else 0
        else: cost += ca(W[p]["attempts"], st["whole"], **kw); ok_ += int(W[p]["passed_strict"])
    print(f"  cascade without retry ({nm}): success {ok_ / len(P):.2f}, cost {ratio_txt(cost / ok_ / tpr(W, 'whole', P, **kw) if ok_ else float('nan'))}")
print(f"  sr retries: {sum(S[p]['n_attempts'] > 1 for p in P)}, solved {sum(S[p]['n_attempts'] > 1 and S[p]['passed_strict'] for p in P)} ; first-attempt errors: {dict(collections.Counter(S[p]['first_error'] for p in P if S[p]['first_error']))}")
for nm, Xc, Xl in (("whole", W1, W), ("sr", S1, S)):
    t = collections.Counter((int(Xc[p.split('@')[0] + '::descriptive']["passed"]), int(Xl[p]["passed_strict"])) for p in P)
    print(f"  {nm:8s} short {np.mean([Xc[p.split('@')[0] + '::descriptive']['passed'] for p in P]):.2f} -> long {np.mean([Xl[p]['passed_strict'] for p in P]):.2f} | correct->wrong {t[(1, 0)]}, wrong->correct {t[(0, 1)]}, p = {mcn(t[(1, 0)], t[(0, 1)]):.4f}")
