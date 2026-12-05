"""Autopsy of the edited regions in the pairs where search/replace fails and the whole file passes.

Pairs: search/replace (sr) wrong, whole file correct, both applied and both touching every region of the
reference (within one line). The regions changed by each format are compared in the coordinates of the `before`
file (non-blank lines, trailing spaces removed):
  (a) the whole file changed at least one place that sr did not touch (a secondary change missed by sr);
  (b) every region of the whole file overlaps a region of sr: same places, different content.
Causal test for (a): the regions of the whole file missing from sr are grafted onto the sr output and the tests
are run again. Main analysis on the exploration half; results on all data are descriptive.
"""
import os as _os
ROOT = _os.environ.get("EDITPLAN_ROOT") or _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys, collections
sys.path.insert(0, ROOT + "/analysis/offline")
from common import *

def hunks(before_n, code_n):
    """Changed regions of an edited program."""
    return regions(before_n, code_n)

def map_equal(before_n, code_n):
    """Functions mapping a line of the original file to the edited program (unchanged line, insertion point)."""
    ops = [o for o in difflib.SequenceMatcher(None, before_n, code_n, autojunk=False).get_opcodes() if o[0] == "equal"]
    def at(i):  # line index -> index in code_n (unchanged line)
        for _, i1, i2, j1, j2 in ops:
            if i1 <= i < i2: return j1 + (i - i1)
        return None
    def boundary(i):  # insertion position before line i
        for _, i1, i2, j1, j2 in ops:
            if i1 <= i < i2: return j1 + (i - i1)
            if i == i2: return j2
        return None
    return at, boundary

def graft(before_n, sr_n, whole_n, extra):
    """Apply the regions ``extra`` of the whole-file edit to the sr output; None if they cannot be placed."""
    at, boundary = map_equal(before_n, sr_n); out = list(sr_n)
    for i1, i2, j1, j2 in sorted(extra, key=lambda h: -h[0]):
        if i1 < i2:
            s, e = at(i1), at(i2 - 1)
            if s is None or e is None or e + 1 - s != i2 - i1 or out[s:e + 1] != before_n[i1:i2]: return None
            out[s:e + 1] = whole_n[j1:j2]
        else:
            s = boundary(i1)
            if s is None: return None
            out[s:s] = whole_n[j1:j2]
    return "\n".join(out) + "\n"

def autopsy(model, which, verbose=0):
    """Classify the pairs of one model and half (``"all"`` for all data) and run the graft test."""
    W, S, F = load(model)
    P = sorted(W) if which == "all" else half(sorted(W), which)
    both = [p for p in P if W[p]["final_code"] is not None and S[p]["final_code"] is not None]
    pairs = [p for p in both if W[p]["passed"] and not S[p]["passed"]
             and complete(p, W[p]["final_code"]) and complete(p, S[p]["final_code"])]
    rows = []
    for p in pairs:
        b = norm(PB[p]["before"]); wn = norm(W[p]["final_code"]); sn = norm(S[p]["final_code"]); g = regions(b, norm(PB[p]["after"]))
        Hw, Hs = hunks(b, wn), hunks(b, sn)
        extra_w = [h for h in Hw if not any(overlaps(h, x) for x in Hs)]
        extra_s = [h for h in Hs if not any(overlaps(h, x) for x in Hw)]
        rows.append({"pid": p, "type": "a" if extra_w else "b", "extra_whole": len(extra_w), "extra_sr": len(extra_s),
                     "extra_outside_reference": sum(not any(overlaps(h, x) for x in g) for h in extra_w),
                     "graft": graft(b, sn, wn, extra_w) if extra_w else None,
                     "extra_txt": [" | ".join(wn[h[2]:h[3]])[:160] or "(deletion)" for h in extra_w]})
    # local tests: the whole file must pass and sr fail; then the graft
    items = []
    for r in rows:
        t = PB[r["pid"]]["tests"]
        items += [(W[r["pid"]]["final_code"], t), (S[r["pid"]]["final_code"], t)] + ([(r["graft"], t)] if r["graft"] else [])
    res = E.run_many(items, 60) if items else []
    k = 0
    for r in rows:
        r["whole_local"] = res[k]["status"] == "pass"; r["sr_local"] = res[k + 1]["status"] == "pass"; k += 2
        if r["graft"]: r["graft_passes"] = res[k]["status"] == "pass"; k += 1
        else: r["graft_passes"] = None
    return rows, len(P), len(both)

if __name__ == "__main__":
    for model in ("7B", "14B"):
        for which in ("exploration", "all"):
            rows, n, nb = autopsy(model, which)
            valid = [r for r in rows if r["whole_local"] and not r["sr_local"]]
            a = [r for r in valid if r["type"] == "a"]; bb = [r for r in valid if r["type"] == "b"]
            fixed = [r for r in a if r["graft_passes"]]
            print(f"\n=== {model} | {which}: {n} problems, {nb} applied by both ; pairs sr wrong / whole correct, all regions touched: {len(rows)} "
                  f"(of which {len(valid)} reproduced locally)")
            print(f"  type (a) {len(a)}  | type (b) {len(bb)}  | share of (a) {len(a) / max(1, len(valid)):.0%}")
            print(f"  graft of the missing regions: {len(fixed)}/{len(a)} pairs (a) become correct "
                  f"({sum(r['graft'] is None for r in a)} grafts impossible)")
            print(f"  extra regions of the whole file outside the reference: {sum(r['extra_outside_reference'] for r in a)} / {sum(r['extra_whole'] for r in a)}")
            print(f"  (b) with extra regions on the sr side: {sum(r['extra_sr'] > 0 for r in bb)}/{len(bb)}")
            if which == "exploration":
                for r in a: print("   (a)", r["pid"], "| graft correct:", r["graft_passes"], "|", r["extra_txt"][:2])
                for r in bb: print("   (b)", r["pid"])
