"""14B, exploration half: the same 50 tasks (descriptive instructions) as short files and as 2,000-token files.

Then a preview of the length-threshold planner on the 100 exploration problems (50 short + 50 long), and the
"shortest reference output" criterion on long files. No confirmation data are used.
"""
import os as _os
ROOT = _os.environ.get("EDITPLAN_ROOT") or _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
exec(open(ROOT + "/analysis/long/exploration_14b.py").read().split("# ---- surrounding code damaged by the whole file")[0].replace("print(", "(lambda *a, **k: None)("))
from common import load as load1
W1, S1, F1 = load1("14B")
Pc = [p.split("@")[0] + "::descriptive" for p in P]
assert all(p in W1 for p in Pc)
st1 = {"whole": float(np.median([W1[p]["attempts"][0]["input_tokens"] - F1.loc[p, "before_tokens"] - F1.loc[p, "instr_tokens"] for p in W1])),
       "sr": float(np.median([S1[p]["attempts"][0]["input_tokens"] - F1.loc[p, "before_tokens"] - F1.loc[p, "instr_tokens"] for p in S1]))}
def tpr1(X, ps, st, **kw):
    """Cost per solved task on short files (test success)."""
    return sum(cost_attempts(X[p]["attempts"], st, **kw) for p in ps) / max(1, sum(X[p]["passed"] for p in ps))
print("=== Same 50 tasks, 14B, descriptive instruction")
print(f"  short files: whole file {np.mean([W1[p]['passed'] for p in Pc]):.2f}, sr {np.mean([S1[p]['passed'] for p in Pc]):.2f} | "
      f"cost sr / whole file w1 {tpr1(S1, Pc, st1['sr']) / tpr1(W1, Pc, st1['whole']):.2f}, w5 cache {tpr1(S1, Pc, st1['sr'], w=5, cache=0.1) / tpr1(W1, Pc, st1['whole'], w=5, cache=0.1):.2f}")
print(f"  long files : whole file {np.mean([ok(W, p) for p in P]):.2f} strict / {np.mean([W[p]['passed_tests_only'] for p in P]):.2f} tests only, "
      f"sr {np.mean([ok(S, p) for p in P]):.2f} | cost sr / whole file w1 {tpr(S, P) / tpr(W, P):.2f}, w5 cache {tpr(S, P, w=5, cache=0.1) / tpr(W, P, w=5, cache=0.1):.2f}")
tw = lambda ps: np.mean([S[p]["passed_tests_only"] - W[p]["passed_tests_only"] for p in ps]); lo, hi = boot(tw)
print(f"  long, test-only difference sr - whole file: {tw(P) * 100:+.0f} points [{lo * 100:+.0f} ; {hi * 100:+.0f}]")
# short -> long transitions by format, task by task
import collections
for nm, Xc, Xl in (("whole", W1, W), ("sr", S1, S)):
    t = collections.Counter((int(Xc[pc]["passed"]), int(Xl[p]["passed_strict"])) for pc, p in zip(Pc, P))
    print(f"  {nm:8s} short->long (strict): correct->correct {t[(1, 1)]}, correct->wrong {t[(1, 0)]}, wrong->correct {t[(0, 1)]}, wrong->wrong {t[(0, 0)]}")
print(f"  generation time at 14B, long files: whole file {10101.8 / 60:.0f} min, sr {3361.2 / 60:.0f} min (with retries), i.e. x{10101.8 / 3361.2:.1f}")

# ---- length-threshold planner, 100 exploration problems
print("\n=== Planner preview (exploration only: 50 short + 50 long)")
items = [("c", pc, F1.loc[pc, "before_tokens"]) for pc in Pc] + [("l", p, F.loc[p, "before_tokens"]) for p in P]
def outcome(kind, pid, fmt, **kw):
    """(cost, success) of a format on a short ("c") or long ("l") problem."""
    if kind == "c":
        X = W1 if fmt == "whole" else S1; return cost_attempts(X[pid]["attempts"], st1[fmt], **kw), int(X[pid]["passed"])
    X = W if fmt == "whole" else S; return cost_attempts(X[pid]["attempts"], ST[fmt], **kw), int(X[pid]["passed_strict"])
for nm, kw in SC.items():
    res = {}
    for pol, choose in (("always whole", lambda L: "whole"), ("always sr", lambda L: "sr"),
                        ("threshold 600 tokens", lambda L: "sr" if L >= 600 else "whole"), ("threshold 1,000 tokens", lambda L: "sr" if L >= 1000 else "whole")):
        cs = [outcome(k, pid, choose(L), **kw) for k, pid, L in items]
        res[pol] = (sum(c for c, _ in cs) / max(1, sum(o for _, o in cs)), np.mean([o for _, o in cs]))
    orc = []
    for k, pid, L in items:
        a, b = outcome(k, pid, "whole", **kw), outcome(k, pid, "sr", **kw)
        orc.append(min([a, b], key=lambda x: (-x[1], x[0])))
    res["oracle"] = (sum(c for c, _ in orc) / sum(o for _, o in orc), np.mean([o for _, o in orc]))
    base = res["always whole"][0]
    print(f"  {nm:9s} " + " | ".join(f"{k}: success {v[1]:.2f}, cost {v[0] / base:.2f}" for k, v in res.items()))
# H3 on long files
print("\n=== H3 on long files: the shortest reference output is sr for", sum(F.loc[p, "gold_sr_tokens"] < F.loc[p, "gold_whole_tokens"] for p in P), "tasks out of 50")
