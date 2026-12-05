"""Long files, 14B (4-bit), 2,000-token level: CONFIRMATION half (confirmatory analysis).

Rules fixed before reading these results:
- decision criteria A and B; non-inferiority margin of 5 points (from the power analysis);
- planner: length threshold TAU = 1,000 tokens (chosen on the exploration half, where 600 and 1,000 gave the
  same result);
- cascade: search/replace, then the whole file if the blocks cannot be applied, without retry (the variant
  retained on the exploration half).
"""
import os as _os
ROOT = _os.environ.get("EDITPLAN_ROOT") or _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import os
TAU = 1000
src = open(ROOT + "/analysis/long/exploration_14b.py").read()
src = src.replace('D = ROOT + "/results/long/qwen2.5-coder-14b-4bit_L2000_exploration/"', 'D = ROOT + "/results/long/qwen2.5-coder-14b-4bit_L2000_confirmation/"')
src = src.replace('TAG = "long_qwen2.5-coder-14b-4bit_L2000_exploration"', 'TAG = "long_qwen2.5-coder-14b-4bit_L2000_confirmation"')
src = src.replace('levels=[2000]), "exploration")', 'levels=[2000]), "confirmation")')
exec(src.split("# ---- surrounding code damaged by the whole file")[0])
from math import comb
def mcn(b, c):
    """Exact two-sided McNemar p-value."""
    n = b + c
    return 1.0 if n == 0 else min(1, 2 * sum(comb(n, k) for k in range(0, min(b, c) + 1)) / 2 ** n)
def boot_vals(fn, n=4000):
    """Task-bootstrap distribution of ``fn``."""
    return np.array([fn([P[i] for i in rng.choice(len(P), len(P))]) for _ in range(n)])
print("\n=== Non-inferiority (5-point margin), one-sided 95% lower bound")
import re, collections
nw = lambda c: [re.sub(r"\s+", "", l) for l in (c or "").replace("\r\n", "\n").split("\n") if l.strip()]
def lost(p, X):
    """Lines of surrounding code lost by an answer."""
    out = collections.Counter(nw(X[p]["final_code"])); need = collections.Counter(l for pc in PR[p]["padding"] for l in nw(pc))
    return sum(max(0, k - out[l]) for l, k in need.items())
tol = lambda X, p: int(X[p]["final_code"] is not None and X[p]["passed_tests_only"] and lost(p, X) == 0)
pvals = {}
for lab, f in (("strict", lambda X, p: X[p]["passed_strict"]), ("tolerant", tol), ("tests only", lambda X, p: X[p]["passed_tests_only"])):
    v = boot_vals(lambda ps: np.mean([f(S, p) - f(W, p) for p in ps]))
    pt = np.mean([f(S, p) - f(W, p) for p in P])
    pni = float(np.mean(v <= -0.05))
    if lab == "strict": pvals["H_non_inferiority (strict)"] = pni
    print(f"  {lab:12s} difference sr - whole file {pt * 100:+.0f} points ; one-sided lower bound {np.percentile(v, 5) * 100:+.1f} ; p(non-inf.) ~ {pni:.3f}")
v = boot_vals(lambda ps: tpr(S, ps) / tpr(W, ps))
pvals["H_cost (sr < 0.8 x whole file, w=1)"] = float(np.mean(v >= 0.8))
b = sum(W[p]["intact"] and not S[p]["intact"] for p in P); c = sum(S[p]["intact"] and not W[p]["intact"] for p in P)
pvals["H_integrity (McNemar)"] = mcn(b, c)
both = [p for p in P if S[p]["final_code"] is not None]
b2 = sum(W[p]["intact"] and not S[p]["intact"] for p in both); c2 = sum(S[p]["intact"] and not W[p]["intact"] for p in both)
print(f"\n=== Integrity: whole file intact {sum(W[p]['intact'] for p in P)}, sr {sum(S[p]['intact'] for p in P)} ; whole file only {b}, sr only {c}, p = {mcn(b, c):.4f}"
      f" | sr applied ({len(both)}): whole file only {b2}, sr only {c2}, p = {mcn(b2, c2):.5f}")
def kind(p, X):
    """Integrity class of an answer."""
    if X[p]["final_code"] is None: return "not applied"
    if X[p]["intact"]: return "intact"
    n = lost(p, X); return "deletion" if n >= 10 else ("change of neighbouring code" if n > 0 else "form or order only")
for nm, X in (("whole", W), ("sr", S)):
    print(f"  {nm:8s}", dict(collections.Counter(kind(p, X) for p in P)))
    for p in P:
        k = kind(p, X)
        if k not in ("intact", "not applied"): print(f"     {p.split('@')[0]:24s} {k:28s} lines lost {lost(p, X):3d} | tests {'ok' if X[p]['passed_tests_only'] else 'fail'}")
print("\n=== Cascade without retry")
for nm, kw in SC.items():
    cost = 0; ok_ = 0
    for p in P:
        a0 = S[p]["attempts"][0]; cost += cost_attempts([a0], ST["sr"], **kw)
        if a0["ok"]: ok_ += int(S[p]["passed_strict"]) if S[p]["n_attempts"] == 1 else 0
        else: cost += cost_attempts(W[p]["attempts"], ST["whole"], **kw); ok_ += int(W[p]["passed_strict"])
    print(f"  {nm:9s} success {ok_ / 50:.2f}, cost x{cost / ok_ / tpr(W, P, **kw):.2f} of the whole file (sr alone x{tpr(S, P, **kw) / tpr(W, P, **kw):.2f})")
for p in P:
    if S[p]["n_attempts"] > 1: print("   retry:", p.split("@")[0], S[p]["first_error"], "| final applied", S[p]["final_code"] is not None, "| strict sr", S[p]["passed_strict"], "| strict whole file", W[p]["passed_strict"])
print("\n=== Holm (main hypotheses, confirmation)")
items = sorted(pvals.items(), key=lambda kv: kv[1]); m = len(items)
for i, (k, pv) in enumerate(items):
    print(f"  {k:40s} p = {pv:.4f} ; Holm threshold {0.05 / (m - i):.4f} -> {'H0 rejected' if pv <= 0.05 / (m - i) else 'not rejected'}")
