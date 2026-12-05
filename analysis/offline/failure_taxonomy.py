"""Automatic taxonomy of the failures, and decomposition of the discordant pairs (whole file correct / sr wrong).

For an answer that fails the tests (the hidden tests remain the only correctness criterion):
  E7  truncation: not applied, and the last attempt was cut at the token limit;
  E6  application or format failure: not applied, without truncation;
  E1  a region of the reference left untouched (within one line);
  E4  collateral damage: lines of the original file replaced or deleted outside the regions of the reference
      (within one line); collateral damage and unnecessary changes cannot be told apart without the tests;
  E2  right regions, wrong content: neither E1 nor E4.
Priority order: E7, E6, E1, E4, E2. Coordinates: non-blank lines of the `before` file, trailing spaces removed.
"""
import os as _os
ROOT = _os.environ.get("EDITPLAN_ROOT") or _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys, collections
sys.path.insert(0, ROOT + "/analysis/offline")
from common import *

def collateral(pid, code, tol=1):
    """Number of original lines changed outside the regions of the reference (within ``tol`` lines)."""
    b = norm(PB[pid]["before"]); g = regions(b, norm(PB[pid]["after"])); m = regions(b, norm(code))
    near = set()
    for i1, i2, _, _ in g:
        near.update(range(max(0, i1 - tol), i2 + tol + (1 if i1 == i2 else 0)))
    return sum(1 for i1, i2, _, _ in m for i in range(i1, i2) if i not in near)

def category(pid, r):
    """Failure category of a result row."""
    if r["final_code"] is None:
        return "E7" if r["attempts"][-1]["finish"] == "length" else "E6"
    if not complete(pid, r["final_code"]): return "E1"
    if collateral(pid, r["final_code"]) > 0: return "E4"
    return "E2"

LAB = {"E7": "truncation", "E6": "application/format", "E1": "region untouched", "E4": "collateral damage", "E2": "right regions, wrong content"}

def run(model, which):
    """Category counts of the failures of one model and half (``"all"`` for all data)."""
    W, S, F = load(model)
    P = sorted(W) if which == "all" else half(sorted(W), which)
    out = {}
    for fmt, X in (("whole", W), ("sr", S)):
        fails = [p for p in P if not X[p]["passed"]]
        out[fmt] = collections.Counter(category(p, X[p]) for p in fails)
    both = [p for p in P if W[p]["final_code"] is not None and S[p]["final_code"] is not None]
    disc = [p for p in both if W[p]["passed"] and not S[p]["passed"]]
    rev = [p for p in both if S[p]["passed"] and not W[p]["passed"]]
    out["disc"] = collections.Counter(category(p, S[p]) for p in disc)
    out["rev"] = collections.Counter(category(p, W[p]) for p in rev)
    out["n"] = len(P); out["n_disc"] = len(disc); out["n_rev"] = len(rev)
    # application side: sr not applied while the whole file is correct
    out["sr_not_applied_whole_correct"] = sum(S[p]["final_code"] is None and W[p]["passed"] for p in P)
    return out

if __name__ == "__main__":
    fmt_c = lambda c, tot: " ; ".join(f"{k} {LAB[k]} {c.get(k, 0)} ({c.get(k, 0) / max(1, tot):.0%})" for k in ("E7", "E6", "E1", "E4", "E2"))
    for model in ("7B", "14B"):
        for which in ("exploration", "all"):
            o = run(model, which)
            print(f"\n=== {model} | {which} ({o['n']} problems)")
            for fmt in ("whole", "sr"):
                tot = sum(o[fmt].values()); print(f"  failures {fmt:5s} ({tot}): {fmt_c(o[fmt], tot)}")
            print(f"  gap whole file / sr: {o['sr_not_applied_whole_correct']} problems where sr does not apply and the whole file is correct")
            print(f"  applied by both, whole file correct and sr wrong ({o['n_disc']}): {fmt_c(o['disc'], o['n_disc'])}")
            print(f"  applied by both, sr correct and whole file wrong ({o['n_rev']}): {fmt_c(o['rev'], o['n_rev'])}")
