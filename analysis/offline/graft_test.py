"""Causal test on the discordant pairs (whole file correct, sr wrong, both applied).

The sr output is corrected for a single defect and the hidden tests are run again:
  - omission: the regions of the whole file that sr did not touch are grafted onto sr;
  - collateral damage: the original code is restored in the regions changed by sr entirely outside the reference.
If the corrected output passes, the corrected defect suffices to explain the failure. Pairs whose outcome does not
reproduce locally (missing dependencies) are left out.
"""
import os as _os
ROOT = _os.environ.get("EDITPLAN_ROOT") or _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys, collections
sys.path.insert(0, ROOT + "/analysis/offline")
from common import *
from block_autopsy import graft, map_equal
from failure_taxonomy import collateral

def revert_outside(pid, sr_code, tol=1):
    """sr output with the original code restored in the regions changed entirely outside the reference."""
    b = norm(PB[pid]["before"]); sn = norm(sr_code); g = regions(b, norm(PB[pid]["after"]))
    near = set()
    for i1, i2, _, _ in g: near.update(range(max(0, i1 - tol), i2 + tol + (1 if i1 == i2 else 0)))
    hs = [h for h in regions(b, sn) if h[0] < h[1] and not any(i in near for i in range(h[0], h[1]))]
    if not hs: return None
    out = list(sn)
    for i1, i2, j1, j2 in sorted(hs, key=lambda h: -h[2]): out[j1:j2] = b[i1:i2]
    return "\n".join(out) + "\n"

for model in ("7B", "14B"):
    W, S, F = load(model)
    for which in ("exploration", "all"):
        P = sorted(W) if which == "all" else half(sorted(W), which)
        both = [p for p in P if W[p]["final_code"] is not None and S[p]["final_code"] is not None]
        disc = [p for p in both if W[p]["passed"] and not S[p]["passed"]]
        jobs, meta = [], []
        for p in disc:
            b = norm(PB[p]["before"]); wn = norm(W[p]["final_code"]); sn = norm(S[p]["final_code"])
            Hw, Hs = regions(b, wn), regions(b, sn)
            missing = [h for h in Hw if not any(overlaps(h, x) for x in Hs)]
            g1 = graft(b, sn, wn, missing) if missing else None
            g2 = revert_outside(p, S[p]["final_code"]) if collateral(p, S[p]["final_code"]) > 0 else None
            t = PB[p]["tests"]
            meta.append((p, g1 is not None, g2 is not None, complete(p, W[p]["final_code"]) and not complete(p, S[p]["final_code"])))
            jobs += [(W[p]["final_code"], t), (S[p]["final_code"], t), (g1 or "raise SystemExit(1)\n", t), (g2 or "raise SystemExit(1)\n", t)]
        res = E.run_many(jobs, 60) if jobs else []
        ok = lambda i: res[i]["status"] == "pass"
        c = collections.Counter()
        for k, (p, has1, has2, omission) in enumerate(meta):
            if not (ok(4 * k) and not ok(4 * k + 1)): c["not reproduced"] += 1; continue
            c["pairs"] += 1
            fix1, fix2 = has1 and ok(4 * k + 2), has2 and ok(4 * k + 3)
            c["graft of the missing regions possible"] += has1; c["... and sufficient"] += fix1
            c["restoring the original outside the reference possible"] += has2; c["... and sufficient "] += fix2
            c["fixed by one of the two"] += (fix1 or fix2)
            c["of which 'omission' pairs"] += omission; c["'omission' pairs fixed by the graft"] += (omission and fix1)
        print(f"{model} | {which}: {len(disc)} discordant pairs ->", dict(c))
