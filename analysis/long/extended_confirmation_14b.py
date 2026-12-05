"""14B (4-bit), confirmation half: the four confirmatory hypotheses on the full confirmation set.

The confirmation set was defined before the confirmation results were read: the confirmation tasks at both
long-file levels (1,000 and 2,000 tokens), together with their short versions. Each task contributes three items
(short, 1,000 tokens, 2,000 tokens); success is the test result on short files and strict success on long files.

Hypotheses (task bootstrap, 8,000 resamples; Holm's correction over the four):
  H_cost       the length-threshold planner (TAU = 1,000 tokens, frozen) costs less per solved task than always
               rewriting the whole file, at equal token prices;
  H_planner    the planner is non-inferior to the whole file within 5 points of success;
  H_sr_long    search/replace alone is non-inferior to the whole file within 5 points on long files;
  H_integrity  the whole file damages the surrounding code more often than search/replace (long files, exact McNemar
               test on `intact`, a non-applied search/replace answer counting as not intact).
"""
import os as _os
ROOT = _os.environ.get("EDITPLAN_ROOT") or _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys
sys.path[:0] = [ROOT + "/src", ROOT + "/analysis/offline"]
import numpy as np, pandas as pd, editfmt as E, longfiles as LF
from common import load as load1
from math import comb
TAU, MARGIN, B = 1000, 0.05, 8000
ca = lambda atts, s, w=1, cache=None: sum((a["input_tokens"] - (1 - cache) * s if (cache is not None and i == 0) else a["input_tokens"]) + w * a["output_tokens"] for i, a in enumerate(atts))
SC = {"w1": dict(w=1), "w5": dict(w=5), "w5 cache": dict(w=5, cache=0.1)}
def mcn(b, c):
    """Exact two-sided McNemar p-value."""
    n = b + c; return 1.0 if n == 0 else min(1, 2 * sum(comb(n, k) for k in range(0, min(b, c) + 1)) / 2 ** n)
def prefix(X, F):
    """Median number of input tokens of the static prompt prefix."""
    return float(np.median([X[p]["attempts"][0]["input_tokens"] - F.loc[p, "before_tokens"] - F.loc[p, "instr_tokens"] for p in X]))

W1, S1, F1 = load1("14B"); st1 = {"whole": prefix(W1, F1), "sr": prefix(S1, F1)}
items = []
for level in (1000, 2000):
    D = ROOT + f"/results/long/qwen2.5-coder-14b-4bit_L{level}_confirmation"; TAG = f"long_qwen2.5-coder-14b-4bit_L{level}_confirmation"
    W = {r["pid"]: r for r in E.load_jsonl(f"{D}/{TAG}_whole.jsonl")}; S = {r["pid"]: r for r in E.load_jsonl(f"{D}/{TAG}_sr.jsonl")}
    F = pd.read_csv(f"{D}/features_long.csv").set_index("pid"); st = {"whole": prefix(W, F), "sr": prefix(S, F)}
    for p in sorted(W):
        items.append({"task": p.split("@")[0], "kind": f"L{level}", "L": F.loc[p, "before_tokens"],
                      "whole": (W[p]["attempts"], st["whole"], int(W[p]["passed_strict"])), "sr": (S[p]["attempts"], st["sr"], int(S[p]["passed_strict"])),
                      "w_intact": int(W[p]["intact"]), "s_intact": int(S[p]["intact"])})
tasks = sorted({i["task"] for i in items})
for t in tasks:
    p = t + "::descriptive"
    items.append({"task": t, "kind": "short", "L": F1.loc[p, "before_tokens"],
                  "whole": (W1[p]["attempts"], st1["whole"], int(W1[p]["passed"])), "sr": (S1[p]["attempts"], st1["sr"], int(S1[p]["passed"]))})
by_task = {t: [i for i in items if i["task"] == t] for t in tasks}
choose = {"whole": lambda it: "whole", "sr": lambda it: "sr", "planner": lambda it: "sr" if it["L"] >= TAU else "whole"}
def outcome(its, pol, **kw):
    """(total cost, number solved, number of items) of a policy."""
    r = [(ca(it[choose[pol](it)][0], it[choose[pol](it)][1], **kw), it[choose[pol](it)][2]) for it in its]
    return sum(c for c, _ in r), sum(o for _, o in r), len(r)
def tpr(its, pol, **kw):
    """Cost per solved item."""
    c, s, _ = outcome(its, pol, **kw); return c / max(1, s)
def success(its, pol):
    """Share of items solved."""
    _, s, n = outcome(its, pol); return s / n
long_ = lambda its: [i for i in its if i["kind"] != "short"]

rng = np.random.default_rng(0)
boots = [[i for k in rng.choice(len(tasks), len(tasks)) for i in by_task[tasks[k]]] for _ in range(B)]
print(f"=== Confirmation set: {len(tasks)} tasks x (short, 1,000, 2,000 tokens) = {len(items)} items ; planner threshold {TAU} tokens")
for kind in ("short", "L1000", "L2000"):
    sub = [i for i in items if i["kind"] == kind]
    print(f"  {kind:6s} routed to sr by the planner: {sum(choose['planner'](i) == 'sr' for i in sub)}/{len(sub)} | success whole {success(sub, 'whole'):.2f}, sr {success(sub, 'sr'):.2f}, planner {success(sub, 'planner'):.2f}")
print(f"  all    success whole {success(items, 'whole'):.2f}, sr {success(items, 'sr'):.2f}, planner {success(items, 'planner'):.2f}")
for k, kw in SC.items():
    v = np.array([tpr(b, "planner", **kw) / tpr(b, "whole", **kw) for b in boots])
    print(f"  cost per solved task, planner / whole ({k}): x{tpr(items, 'planner', **kw) / tpr(items, 'whole', **kw):.2f} [{np.percentile(v, 2.5):.2f} ; {np.percentile(v, 97.5):.2f}]")
    if k == "w1": p_cost = float(np.mean(v >= 1))
d_plan = np.array([success(b, "planner") - success(b, "whole") for b in boots])
d_sr = np.array([success(long_(b), "sr") - success(long_(b), "whole") for b in boots])
print(f"  success difference planner - whole: {(success(items, 'planner') - success(items, 'whole')) * 100:+.1f} points [{np.percentile(d_plan, 2.5) * 100:+.1f} ; {np.percentile(d_plan, 97.5) * 100:+.1f}], one-sided lower bound {np.percentile(d_plan, 5) * 100:+.1f}")
print(f"  long files, success difference sr - whole: {(success(long_(items), 'sr') - success(long_(items), 'whole')) * 100:+.1f} points [{np.percentile(d_sr, 2.5) * 100:+.1f} ; {np.percentile(d_sr, 97.5) * 100:+.1f}], one-sided lower bound {np.percentile(d_sr, 5) * 100:+.1f}")
L = long_(items)
b = sum(i["w_intact"] and not i["s_intact"] for i in L); c = sum(i["s_intact"] and not i["w_intact"] for i in L)
print(f"  long files, surrounding code intact: whole {sum(i['w_intact'] for i in L)}/{len(L)}, sr {sum(i['s_intact'] for i in L)}/{len(L)} ; whole only {b}, sr only {c}")
fam = {"H_cost: planner cheaper than the whole file (w=1)": p_cost,
       "H_planner: planner non-inferior (5 points)": float(np.mean(d_plan <= -MARGIN)),
       "H_sr_long: sr non-inferior on long files (5 points)": float(np.mean(d_sr <= -MARGIN)),
       "H_integrity: whole file damages more (McNemar)": mcn(b, c)}
print("\n=== Holm, four confirmatory hypotheses")
for i, (k, pv) in enumerate(sorted(fam.items(), key=lambda kv: kv[1])):
    thr = 0.05 / (len(fam) - i); print(f"  {k:55s} p = {pv:.4f} ; threshold {thr:.4f} -> {'confirmed' if pv <= thr else 'not confirmed'}")
