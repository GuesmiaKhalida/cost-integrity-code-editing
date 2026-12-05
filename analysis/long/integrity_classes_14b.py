"""Long files, 14B, exploration half: classes of answers that do not keep the surrounding code, and tolerant success.

Lines are compared without any whitespace. A line of surrounding code is "lost" if it no longer appears anywhere.
  deletion: at least 10 lines of surrounding code lost;
  change of neighbouring code: 1 to 9 lines lost (content changed);
  form or order only: no line lost (whitespace inside lines, moved imports, changed order).
Tolerant success (sensitivity analysis): tests passed and no line of surrounding code lost (order and whitespace free).
"""
import os as _os
ROOT = _os.environ.get("EDITPLAN_ROOT") or _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys
exec(open(ROOT + "/analysis/long/exploration_14b.py").read().split("# ---- surrounding code damaged by the whole file")[0].replace("print(", "(lambda *a, **k: None)("))
import collections
nw = lambda c: [re.sub(r"\s+", "", l) for l in (c or "").replace("\r\n", "\n").split("\n") if l.strip()]
def lost(p, X):
    """(lines of surrounding code lost, total lines of surrounding code)."""
    out = collections.Counter(nw(X[p]["final_code"]))
    need = collections.Counter(l for pc in PR[p]["padding"] for l in nw(pc))
    return sum(max(0, k - out[l]) for l, k in need.items()), sum(need.values())
def kind(p, X):
    """Integrity class of an answer."""
    if X[p]["final_code"] is None: return "not applied"
    if X[p]["intact"]: return "intact"
    n, tot = lost(p, X)
    return "deletion" if n >= 10 else ("change of neighbouring code" if n > 0 else "form or order only")
for nm, X in (("whole file", W), ("sr", S)):
    c = collections.Counter(kind(p, X) for p in P)
    tol = [int(X[p]["final_code"] is not None and X[p]["passed_tests_only"] and lost(p, X)[0] == 0) for p in P]
    print(f"{nm:12s}", dict(c), f"| tolerant success {np.mean(tol):.2f} (strict {np.mean([ok(X, p) for p in P]):.2f}, tests only {np.mean([X[p]['passed_tests_only'] for p in P]):.2f})")
    for p in P:
        k = kind(p, X)
        if k not in ("intact", "not applied"):
            print(f"   {p.split('@')[0]:22s} {k:28s} lines lost {lost(p, X)[0]}/{lost(p, X)[1]} | tests {'ok' if X[p]['passed_tests_only'] else 'fail'}")
tolW = [int(W[p]["passed_tests_only"] and lost(p, W)[0] == 0) for p in P]; tolS = [int(S[p]["final_code"] is not None and S[p]["passed_tests_only"] and lost(p, S)[0] == 0) for p in P]
dd = lambda ps: np.mean([tolS[P.index(p)] - tolW[P.index(p)] for p in ps]); lo, hi = boot(dd)
print(f"tolerant difference sr - whole file: {dd(P) * 100:+.0f} points [{lo * 100:+.0f} ; {hi * 100:+.0f}]")
