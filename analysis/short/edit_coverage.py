"""Short files, Qwen2.5-Coder-7B: coverage of the reference regions by the applied edits.

For each applied edit: share of the regions changed by the reference that the edit touches (within one line),
whether it touches all of them (complete edit), and the share of lines changed outside them (excess). Compares
the formats on the problems where both apply and computes the success of search/replace under the completeness
of the whole-file edits (counterfactual).
"""
import os as _os
ROOT = _os.environ.get("EDITPLAN_ROOT") or _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
exec(open(ROOT + "/analysis/short/load.py").read())
import difflib, numpy as np
pq = pd.read_parquet(ROOT + "/data/canitedit/test-00000-of-00001.parquet")
PB = {p["pid"]: p for p in E.canitedit_rows_to_problems(pq.to_dict("records"))}
P = sorted(w)
norm = lambda t: [l.rstrip() for l in E.to_lines(t) if l.strip()]   # without blank lines or trailing spaces

def regions(a, b):
    """Changed line ranges (i1, i2) of ``a`` in the diff from ``a`` to ``b``."""
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    return [(i1, i2) for tag, i1, i2, j1, j2 in sm.get_opcodes() if tag != "equal"]

def measure(p, code, tol=1):
    """(share of reference regions touched within ``tol`` lines, all touched, share of changed lines outside them)."""
    b = norm(PB[p]["before"])
    g = regions(b, norm(PB[p]["after"])); m = regions(b, norm(code))
    if not g: return None
    touched = sum(any(mi1 <= gi2 + tol and mi2 >= gi1 - tol for mi1, mi2 in m) for gi1, gi2 in g)
    mlines = set(i for i1, i2 in m for i in range(i1, max(i2, i1 + 1)))
    glines = set(i for i1, i2 in g for i in range(i1 - tol, max(i2, i1 + 1) + tol))
    excess = len(mlines - glines) / max(1, len(b))
    return touched / len(g), touched == len(g), excess

rows = []
for p in P:
    for fmt, R in (("whole", w), ("sr", s)):
        r = R[p]
        if r["final_code"] is None: continue
        mm = measure(p, r["final_code"])
        if mm is None: continue
        rows.append({"pid": p, "fmt": fmt, "passed": r["passed"], "coverage": mm[0], "complete": mm[1], "excess": mm[2]})
D = pd.DataFrame(rows)
print("Coverage of the reference regions (applied edits):")
print(D.groupby(["fmt", "passed"]).agg(n=("pid", "size"), coverage=("coverage", "mean"), all_touched=("complete", "mean"), excess=("excess", "mean")).round(3))
# paired: problems where both formats have an applied edit
both = set(D[D.fmt == "sr"].pid) & set(D[D.fmt == "whole"].pid)
Q = D[D.pid.isin(both)].pivot(index="pid", columns="fmt", values="complete")
print(f"\nOn the {len(both)} problems where both formats apply: all regions touched: whole {Q.whole.mean():.3f}, sr {Q.sr.mean():.3f}")
n_sr_inc = int((~Q.sr.astype(bool) & Q.whole.astype(bool)).sum()); n_whole_inc = int((Q.sr.astype(bool) & ~Q.whole.astype(bool)).sum())
print("  sr incomplete but whole complete:", n_sr_inc, "; the reverse:", n_whole_inc)
# link with success
S_ = D[D.fmt == "sr"]
print(f"\nsr: pass rate when all regions are touched {S_[S_.complete].passed.mean():.3f} (n={S_.complete.sum()}), otherwise {S_[~S_.complete].passed.mean():.3f} (n={(~S_.complete).sum()})")
W_ = D[D.fmt == "whole"]
print(f"whole: pass rate when all regions are touched {W_[W_.complete].passed.mean():.3f} (n={W_.complete.sum()}), otherwise {W_[~W_.complete].passed.mean():.3f} (n={(~W_.complete).sum()})")

from scipy.stats import binomtest
print(f"\nPaired test (sr incomplete and whole complete = {n_sr_inc} against the reverse = {n_whole_inc}): p =", round(binomtest(n_whole_inc, n_sr_inc + n_whole_inc, 0.5).pvalue, 4))
C = D[D.pid.isin(both)].pivot(index="pid", columns="fmt", values=["complete", "passed"])
bothc = C[(C[("complete", "sr")] == True) & (C[("complete", "whole")] == True)]
print(f"Problems where both formats touch all regions: n={len(bothc)} ; pass rate whole {bothc[('passed','whole')].mean():.3f}, sr {bothc[('passed','sr')].mean():.3f}")
# counterfactual: sr with the completeness of whole
pc = C[("complete", "sr")].mean(); pw = C[("complete", "whole")].mean()
s_c = C[C[("complete", "sr")] == True][("passed", "sr")].mean(); s_i = C[C[("complete", "sr")] == False][("passed", "sr")].mean()
print(f"sr observed {C[('passed','sr')].mean():.3f} ; whole {C[('passed','whole')].mean():.3f} ; sr with the completeness of whole (counterfactual) {pw*s_c + (1-pw)*s_i:.3f}")
