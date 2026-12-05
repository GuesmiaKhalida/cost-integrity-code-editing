"""Long files, 14B (4-bit), 2,000-token level, exploration half: decision criteria and analysis.

The decision criteria were fixed before the results (main measure: strict success; cost per solved task at
w = 5 with a cached prefix, w = 1 also reported):
  A (methodological paper): search/replace costs at most 0.8 times the whole file for a loss of strict success
    of at most 5 points;
  B (safety angle): the whole file keeps the surrounding code intact in fewer than 90% of the answers, or its
    strict success is at least 5 points below its test-only success.
The script prints the criteria with task-bootstrap intervals, then the whole-file answers that do not keep the
surrounding code. The first part (up to the marker below) is also executed by other scripts of this folder.
"""
import os as _os
ROOT = _os.environ.get("EDITPLAN_ROOT") or _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys, json, re, collections
sys.path[:0] = [ROOT + "/src", ROOT + "/analysis/offline"]
import numpy as np, pandas as pd
import editfmt as E, longfiles as LF
rng = np.random.default_rng(0)
D = ROOT + "/results/long/qwen2.5-coder-14b-4bit_L2000_exploration/"
TAG = "long_qwen2.5-coder-14b-4bit_L2000_exploration"
W = {r["pid"]: r for r in E.load_jsonl(D + TAG + "_whole.jsonl")}
S = {r["pid"]: r for r in E.load_jsonl(D + TAG + "_sr.jsonl")}
F = pd.read_csv(D + "features_long.csv").set_index("pid")
PR = {p["pid"]: p for p in LF.select_shard(LF.load_long(ROOT + "/data/canitedit_long.jsonl", levels=[2000]), "exploration")}
P = sorted(W); assert len(P) == 50 and set(P) == set(S) == set(PR)

def st_prefix(X):
    """Median number of input tokens of the static prompt prefix."""
    return float(np.median([X[p]["attempts"][0]["input_tokens"] - F.loc[p, "before_tokens"] - F.loc[p, "instr_tokens"] for p in P]))
ST = {"whole": st_prefix(W), "sr": st_prefix(S)}
def cost_attempts(atts, st, w=1, cache=None):
    """Weighted cost of a list of attempts; with ``cache``, the static prefix of the first attempt costs ``cache``."""
    c = 0
    for i, a in enumerate(atts):
        inp = a["input_tokens"] - (1 - cache) * st if (cache is not None and i == 0) else a["input_tokens"]
        c += inp + w * a["output_tokens"]
    return c
SC = {"w1": dict(w=1), "w5": dict(w=5), "w5 cache": dict(w=5, cache=0.1)}

def boot(fn, n=4000):
    """95% interval of ``fn`` by resampling tasks."""
    idx = np.arange(len(P)); vals = []
    for _ in range(n):
        b = rng.choice(idx, len(idx)); vals.append(fn([P[i] for i in b]))
    return np.percentile(vals, [2.5, 97.5])

ok = lambda X, p: int(X[p]["passed_strict"])
print("=== CRITERIA (50 tasks, 2,000-token level)")
for fmt, X in (("whole file", W), ("sr", S)):
    print(f"  {fmt:12s} strict success {np.mean([ok(X, p) for p in P]):.2f} | tests only {np.mean([X[p]['passed_tests_only'] for p in P]):.2f} "
          f"| surrounding code intact {np.mean([X[p]['intact'] for p in P]):.2f} | applied {np.mean([X[p]['applied'] for p in P]):.2f}")
d = lambda ps: np.mean([ok(S, p) - ok(W, p) for p in ps])
b_ = sum(ok(W, p) and not ok(S, p) for p in P); c_ = sum(ok(S, p) and not ok(W, p) for p in P)
from math import comb
pmc = min(1, 2 * sum(comb(b_ + c_, k) for k in range(0, min(b_, c_) + 1)) / 2 ** (b_ + c_))
lo, hi = boot(d)
print(f"  strict difference sr - whole file: {d(P) * 100:+.0f} points [{lo * 100:+.0f} ; {hi * 100:+.0f}] ; whole file only correct {b_}, sr only correct {c_}, exact McNemar p = {pmc:.3f}")
def tpr(X, ps, **kw):
    """Cost per solved task (strict success)."""
    return sum(cost_attempts(X[p]["attempts"], ST["whole" if X is W else "sr"], **kw) for p in ps) / max(1, sum(ok(X, p) for p in ps))
for nm, kw in SC.items():
    r = lambda ps: tpr(S, ps, **kw) / tpr(W, ps, **kw)
    lo, hi = boot(r)
    print(f"  cost per solved task, sr / whole file ({nm}): {r(P):.2f} [{lo:.2f} ; {hi:.2f}]  (sr {tpr(S, P, **kw):.0f}, whole file {tpr(W, P, **kw):.0f})")
ia = np.mean([W[p]["intact"] for p in P]); gap = np.mean([W[p]["passed_tests_only"] for p in P]) - np.mean([ok(W, p) for p in P])
lo, hi = boot(lambda ps: np.mean([W[p]["intact"] for p in ps]))
print(f"  B: whole file intact {ia:.0%} [{lo:.0%} ; {hi:.0%}] ; tests only - strict = {gap * 100:.0f} points")

# ---- surrounding code damaged by the whole file
print("\n=== Whole file: answers that do not keep the surrounding code")
n1 = lambda c: [l.strip() for l in c.replace("\r\n", "\n").split("\n") if l.strip()]
rows = []
for p in P:
    r = W[p]
    if r["intact"]: continue
    out = r["final_code"] or ""; on = "\n".join(n1(out)); lines = set(n1(out))
    missing = [pc for pc in PR[p]["padding"] if "\n".join(n1(pc)) not in on]
    dele = [pc for pc in missing if n1(pc)[0] not in lines]
    gone_lines = sum(sum(l not in lines for l in n1(pc)) for pc in missing)
    tot_lines = sum(len(n1(pc)) for pc in PR[p]["padding"])
    rows.append({"pid": p.split("@")[0], "tests": r["passed_tests_only"], "finish": r["attempts"][-1]["finish"],
                 "output/expected": round(r["output_tokens"] / F.loc[p, "gold_whole_tokens"], 2),
                 "missing pieces": f"{len(missing)}/{len(PR[p]['padding'])}", "deleted pieces": len(dele),
                 "surrounding lines lost": f"{gone_lines}/{tot_lines}"})
print(pd.DataFrame(rows).to_string(index=False))
print("  sr: applied answers that touched the surrounding code:", sum(S[p]["applied"] and not S[p]["intact"] for p in P))
