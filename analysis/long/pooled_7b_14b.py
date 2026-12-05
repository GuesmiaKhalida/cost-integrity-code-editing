"""Long files, 2,000-token level: pooled results (exploration + confirmation, 100 tasks) for the 7B and 14B models.

Strict and test-only success with paired tests, actual damage to the surrounding code, cost per solved task under
three price scenarios and short -> long transitions, with task-bootstrap intervals. Writes
``outputs/pooled_7b_14b_L2000.csv``.
"""
import os as _os
ROOT = _os.environ.get("EDITPLAN_ROOT") or _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys, re, collections
sys.path[:0] = [ROOT + "/src", ROOT + "/analysis/offline"]
import numpy as np, pandas as pd, editfmt as E, longfiles as LF
from common import load as load1
from math import comb
RUNS = {"14B": [(ROOT + "/results/long/qwen2.5-coder-14b-4bit_L2000_exploration", "long_qwen2.5-coder-14b-4bit_L2000_exploration", "exploration"),
                (ROOT + "/results/long/qwen2.5-coder-14b-4bit_L2000_confirmation", "long_qwen2.5-coder-14b-4bit_L2000_confirmation", "confirmation")],
        "7B": [(ROOT + "/results/long/qwen2.5-coder-7b-16bit_L2000_exploration", "long_qwen2.5-coder-7b-16bit_L2000_exploration", "exploration"),
               (ROOT + "/results/long/qwen2.5-coder-7b-16bit_L2000_confirmation", "long_qwen2.5-coder-7b-16bit_L2000_confirmation", "confirmation")]}
SC = {"w1": dict(w=1), "w5": dict(w=5), "w5 cache": dict(w=5, cache=0.1)}
PR = {p["pid"]: p for p in LF.load_long(ROOT + "/data/canitedit_long.jsonl", levels=[2000])}
nw = lambda c: [re.sub(r"\s+", "", l) for l in (c or "").replace("\r\n", "\n").split("\n") if l.strip()]
def lost(p, X):
    """Lines of surrounding code lost by an answer."""
    out = collections.Counter(nw(X[p]["final_code"])); need = collections.Counter(l for pc in PR[p]["padding"] for l in nw(pc))
    return sum(max(0, k - out[l]) for l, k in need.items())
ca = lambda atts, s, w=1, cache=None: sum((a["input_tokens"] - (1 - cache) * s if (cache is not None and i == 0) else a["input_tokens"]) + w * a["output_tokens"] for i, a in enumerate(atts))
def mcn(b, c):
    """Exact two-sided McNemar p-value."""
    n = b + c; return 1.0 if n == 0 else min(1, 2 * sum(comb(n, k) for k in range(0, min(b, c) + 1)) / 2 ** n)
out = {}
for mk, runs in RUNS.items():
    W1, S1, F1 = load1(mk); rows = []
    for D, TAG, SH in runs:
        W = {r["pid"]: r for r in E.load_jsonl(f"{D}/{TAG}_whole.jsonl")}; S = {r["pid"]: r for r in E.load_jsonl(f"{D}/{TAG}_sr.jsonl")}
        F = pd.read_csv(f"{D}/features_long.csv").set_index("pid")
        st = {f: float(np.median([X[p]["attempts"][0]["input_tokens"] - F.loc[p, "before_tokens"] - F.loc[p, "instr_tokens"] for p in X])) for f, X in (("whole", W), ("sr", S))}
        for p in sorted(W):
            lw, short = lost(p, W), W1[p.split("@")[0] + "::descriptive"]
            rows.append({"sh": SH, "pid": p, "w_strict": W[p]["passed_strict"], "s_strict": S[p]["passed_strict"],
                         "w_tests": W[p]["passed_tests_only"], "s_tests": S[p]["passed_tests_only"],
                         "w_intact": W[p]["intact"], "s_intact": S[p]["intact"], "s_applied": S[p]["final_code"] is not None,
                         "w_damage": W[p]["final_code"] is not None and not W[p]["intact"] and lw > 0,
                         "w_damage_tests": W[p]["final_code"] is not None and not W[p]["intact"] and lw > 0 and W[p]["passed_tests_only"],
                         "s_damage": S[p]["final_code"] is not None and not S[p]["intact"] and lost(p, S) > 0,
                         "w_short": short["passed"], "s_short": S1[p.split("@")[0] + "::descriptive"]["passed"],
                         **{f"cw_{k}": ca(W[p]["attempts"], st["whole"], **kw) for k, kw in SC.items()},
                         **{f"cs_{k}": ca(S[p]["attempts"], st["sr"], **kw) for k, kw in SC.items()}})
    R = pd.DataFrame(rows); out[mk] = R
    rng = np.random.default_rng(0); idx = [rng.integers(0, len(R), len(R)) for _ in range(4000)]
    ci = lambda fn: np.percentile([fn(R.iloc[i]) for i in idx], [2.5, 97.5])
    print(f"\n=== {mk}, 100 tasks (2,000-token level, exploration + confirmation)")
    print(f"  strict whole {R.w_strict.mean():.2f}, sr {R.s_strict.mean():.2f} | tests only whole {R.w_tests.mean():.2f}, sr {R.s_tests.mean():.2f}"
          f" | sr applied {R.s_applied.mean():.2f} | intact whole {R.w_intact.mean():.2f}, sr {R.s_intact.mean():.2f}")
    for lab, a, b in (("strict", "s_strict", "w_strict"), ("tests only", "s_tests", "w_tests")):
        d = lambda X: (X[a].astype(int) - X[b].astype(int)).mean(); lo, hi = ci(d)
        bb = int((R[b] & ~R[a]).sum()); cc = int((R[a] & ~R[b]).sum())
        print(f"  difference {lab:11s} sr - whole {d(R) * 100:+.0f} points [{lo * 100:+.0f} ; {hi * 100:+.0f}], McNemar {bb}/{cc}, p = {mcn(bb, cc):.4f}")
    print(f"  whole, tests only - strict: {(R.w_tests.mean() - R.w_strict.mean()) * 100:.0f} points ({int((R.w_tests & ~R.w_strict).sum())} answers pass the tests but damage the code)")
    bd, cd = int((R.w_damage & ~R.s_damage).sum()), int((R.s_damage & ~R.w_damage).sum())
    print(f"  actual damage: whole {int(R.w_damage.sum())} (of which {int(R.w_damage_tests.sum())} pass the tests), sr {int(R.s_damage.sum())} out of {int(R.s_applied.sum())} applied ; McNemar {bd}/{cd}, p = {mcn(bd, cd):.2e}")
    for k in SC:
        r = lambda X: (X[f"cs_{k}"].sum() / max(1, X.s_strict.sum())) / (X[f"cw_{k}"].sum() / max(1, X.w_strict.sum())); lo, hi = ci(r)
        print(f"  cost per solved task sr / whole ({k}): x{r(R):.2f} [{lo:.2f} ; {hi:.2f}]")
    for nm, c, l in (("whole", "w_short", "w_strict"), ("sr", "s_short", "s_strict")):
        a_, b_ = int((R[c] & ~R[l]).sum()), int((~R[c] & R[l]).sum())
        print(f"  {nm:8s} short {R[c].mean():.2f} -> long {R[l].mean():.2f}: correct->wrong {a_}, wrong->correct {b_}, p = {mcn(a_, b_):.2e}")
    for sh in ("exploration", "confirmation"):
        X = R[R.sh == sh]
        print(f"    {sh:12s} strict {X.w_strict.mean():.2f} / {X.s_strict.mean():.2f} | tests {X.w_tests.mean():.2f} / {X.s_tests.mean():.2f} | damage whole {int(X.w_damage.sum())}, sr {int(X.s_damage.sum())}")
pd.concat([R.assign(model=m) for m, R in out.items()]).to_csv(ROOT + "/outputs/pooled_7b_14b_L2000.csv", index=False)
