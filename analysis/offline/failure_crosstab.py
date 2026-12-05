"""Discordant pairs crossed with the completeness of BOTH outputs.

An untouched region of the reference explains the failure of sr only if the whole file touched it: when both
leave it aside and the whole file passes, the region was not needed.
"""
import os as _os
ROOT = _os.environ.get("EDITPLAN_ROOT") or _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys, collections
sys.path.insert(0, ROOT + "/analysis/offline")
from common import *
from failure_taxonomy import collateral
for model in ("7B", "14B"):
    W, S, F = load(model)
    for which in ("exploration", "all"):
        P = sorted(W) if which == "all" else half(sorted(W), which)
        both = [p for p in P if W[p]["final_code"] is not None and S[p]["final_code"] is not None]
        def lab(p):
            """Mechanism of a pair where the whole file is correct and sr is wrong."""
            cw, cs = complete(p, W[p]["final_code"]), complete(p, S[p]["final_code"])
            if cw and not cs: return "omission (sr incomplete, whole file complete)"
            col = collateral(p, S[p]["final_code"]) > 0 and collateral(p, W[p]["final_code"]) == 0
            if col: return "collateral damage by sr"
            return "wrong content (same regions or region not needed)"
        disc = [p for p in both if W[p]["passed"] and not S[p]["passed"]]
        rev = [p for p in both if S[p]["passed"] and not W[p]["passed"]]
        cd = collections.Counter(lab(p) for p in disc)
        def labr(p):
            """Mechanism of a pair where sr is correct and the whole file is wrong."""
            cw, cs = complete(p, W[p]["final_code"]), complete(p, S[p]["final_code"])
            if cs and not cw: return "omission (whole file incomplete, sr complete)"
            if collateral(p, W[p]["final_code"]) > 0 and collateral(p, S[p]["final_code"]) == 0: return "collateral damage by the whole file"
            return "wrong content"
        cr = collections.Counter(labr(p) for p in rev)
        print(f"\n=== {model} | {which}: {len(both)} applied by both ; net gap {len(disc) - len(rev)} problems ({(len(disc) - len(rev)) / max(1, len(both)) * 100:.1f} points)")
        print(f"  whole file correct / sr wrong ({len(disc)}):", dict(cd))
        print(f"  sr correct / whole file wrong ({len(rev)}):", dict(cr))
