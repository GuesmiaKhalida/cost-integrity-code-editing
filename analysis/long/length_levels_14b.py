"""14B (4-bit): the same tasks as short files and as files of about 500, 1,000 and 2,000 tokens, in one half of the split.

usage: python3 analysis/long/length_levels_14b.py [exploration|confirmation]   (default: exploration)


For each length: strict and test-only success of both formats, integrity of the surrounding code, actual damage by the
whole file, and cost per solved task of search/replace relative to the whole file under three price scenarios, with
task-bootstrap intervals. Then the paired transitions of each format between consecutive lengths.
"""
import os as _os
ROOT = _os.environ.get("EDITPLAN_ROOT") or _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys, re, collections
sys.path[:0] = [ROOT + "/src", ROOT + "/analysis/offline"]
import numpy as np, pandas as pd, editfmt as E, longfiles as LF
from common import load as load1
from math import comb
SC = {"w1": dict(w=1), "w5": dict(w=5), "w5 cache": dict(w=5, cache=0.1)}
ca = lambda atts, s, w=1, cache=None: sum((a["input_tokens"] - (1 - cache) * s if (cache is not None and i == 0) else a["input_tokens"]) + w * a["output_tokens"] for i, a in enumerate(atts))
nw = lambda c: [re.sub(r"\s+", "", l) for l in (c or "").replace("\r\n", "\n").split("\n") if l.strip()]
def mcn(b, c):
    """Exact two-sided McNemar p-value."""
    n = b + c; return 1.0 if n == 0 else min(1, 2 * sum(comb(n, k) for k in range(0, min(b, c) + 1)) / 2 ** n)
def prefix(X, F):
    """Median number of input tokens of the static prompt prefix."""
    return float(np.median([X[p]["attempts"][0]["input_tokens"] - F.loc[p, "before_tokens"] - F.loc[p, "instr_tokens"] for p in X]))

HALF = sys.argv[1] if len(sys.argv) > 1 else "exploration"
W1, S1, F1 = load1("14B")
TASKS = sorted(LF.SPLIT[HALF])
rows = {}   # (length, task) -> dictionary
for t in TASKS:
    p = t + "::descriptive"
    if p not in W1: continue
    rows[("short", t)] = {"w_ok": int(W1[p]["passed"]), "s_ok": int(S1[p]["passed"]), "w_tests": int(W1[p]["passed"]), "s_tests": int(S1[p]["passed"]),
                          "w_intact": None, "w_damage": None, "s_damage": None, "w_att": W1[p]["attempts"], "s_att": S1[p]["attempts"],
                          "st_w": prefix(W1, F1), "st_s": prefix(S1, F1), "file_tokens": F1.loc[p, "before_tokens"]}
for level in (500, 1000, 2000):
    D = ROOT + f"/results/long/qwen2.5-coder-14b-4bit_L{level}_{HALF}"; TAG = f"long_qwen2.5-coder-14b-4bit_L{level}_{HALF}"
    W = {r["pid"]: r for r in E.load_jsonl(f"{D}/{TAG}_whole.jsonl")}; S = {r["pid"]: r for r in E.load_jsonl(f"{D}/{TAG}_sr.jsonl")}
    F = pd.read_csv(f"{D}/features_long.csv").set_index("pid")
    DATA = ROOT + ("/data/canitedit_long_L500.jsonl" if level == 500 else "/data/canitedit_long.jsonl")   # the 500-token level has its own file
    PR = {p["pid"]: p for p in LF.load_long(DATA, levels=[level])}
    stw, sts = prefix(W, F), prefix(S, F)
    def lost(p, X):
        """Lines of surrounding code lost by an answer."""
        out = collections.Counter(nw(X[p]["final_code"])); need = collections.Counter(l for pc in PR[p]["padding"] for l in nw(pc))
        return sum(max(0, k - out[l]) for l, k in need.items())
    for p in W:
        t = p.split("@")[0]
        rows[(f"L{level}", t)] = {"w_ok": int(W[p]["passed_strict"]), "s_ok": int(S[p]["passed_strict"]),
                                  "w_tests": int(W[p]["passed_tests_only"]), "s_tests": int(S[p]["passed_tests_only"]),
                                  "w_intact": int(W[p]["intact"]),
                                  "w_damage": int(W[p]["final_code"] is not None and not W[p]["intact"] and lost(p, W) > 0),
                                  "w_damage_tests": int(W[p]["final_code"] is not None and not W[p]["intact"] and lost(p, W) > 0 and W[p]["passed_tests_only"]),
                                  "s_damage": int(S[p]["final_code"] is not None and not S[p]["intact"] and lost(p, S) > 0),
                                  "w_att": W[p]["attempts"], "s_att": S[p]["attempts"], "st_w": stw, "st_s": sts, "file_tokens": F.loc[p, "before_tokens"]}
LENGTHS = ["short", "L500", "L1000", "L2000"]
common = [t for t in TASKS if all((L, t) in rows for L in LENGTHS)]
rng = np.random.default_rng(0); idx = [rng.integers(0, len(common), len(common)) for _ in range(4000)]
def ratio(L, ts, **kw):
    """Cost per solved task of search/replace divided by that of the whole file."""
    R = [rows[(L, t)] for t in ts]
    cs = sum(ca(r["s_att"], r["st_s"], **kw) for r in R) / max(1, sum(r["s_ok"] for r in R))
    cw = sum(ca(r["w_att"], r["st_w"], **kw) for r in R) / max(1, sum(r["w_ok"] for r in R))
    return cs / cw
print(f"=== 14B, {HALF} half, the same {len(common)} tasks (descriptive instructions) at four lengths")
for L in LENGTHS:
    R = [rows[(L, t)] for t in common]
    line = (f"  {L:6s} file {np.median([r['file_tokens'] for r in R]):5.0f} tokens (median) | success whole {np.mean([r['w_ok'] for r in R]):.2f}, sr {np.mean([r['s_ok'] for r in R]):.2f}"
            f" | tests only whole {np.mean([r['w_tests'] for r in R]):.2f}, sr {np.mean([r['s_tests'] for r in R]):.2f}")
    if L != "short":
        line += (f" | whole intact {np.mean([r['w_intact'] for r in R]):.2f}, actual damage whole {sum(r['w_damage'] for r in R)}"
                 f" (passing the tests {sum(r['w_damage_tests'] for r in R)}), sr {sum(r['s_damage'] for r in R)}")
    print(line)
    for k, kw in SC.items():
        v = [ratio(L, [common[i] for i in ii], **kw) for ii in idx]
        print(f"         cost per solved task sr / whole ({k}): x{ratio(L, common, **kw):.2f} [{np.percentile(v, 2.5):.2f} ; {np.percentile(v, 97.5):.2f}]")
print("\n=== Paired transitions (success: tests on short files, strict on long files)")
for fmt in ("w", "s"):
    for a, b in (("short", "L500"), ("L500", "L1000"), ("short", "L1000"), ("L1000", "L2000"), ("short", "L2000")):
        x = sum(rows[(a, t)][f"{fmt}_ok"] and not rows[(b, t)][f"{fmt}_ok"] for t in common)
        y = sum(rows[(b, t)][f"{fmt}_ok"] and not rows[(a, t)][f"{fmt}_ok"] for t in common)
        print(f"  {'whole' if fmt == 'w' else 'sr':6s} {a:>5s} -> {b:5s}: correct->wrong {x:2d}, wrong->correct {y:2d}, McNemar p = {mcn(x, y):.4f}")
