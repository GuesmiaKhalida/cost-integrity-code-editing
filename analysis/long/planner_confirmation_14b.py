"""14B: length-threshold planner (TAU = 1,000 tokens, frozen) on short and long versions of the same tasks.

For each half: success and relative cost of always rewriting, always search/replace, the threshold rule and
the oracle, by regime (short, long, mixture) and price scenario, with the share of the oracle gain recovered by
the threshold; task-bootstrap intervals for the mixture. Then, on the confirmation half: probability that the
cost ratio search/replace / whole file reaches 1 at w = 1, and short -> long transitions. The first part (up to
the marker below) is also executed by holm_pooled_14b.py.
"""
import os as _os
ROOT = _os.environ.get("EDITPLAN_ROOT") or _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
TAU = 1000
import sys
sys.path[:0] = [ROOT + "/src", ROOT + "/analysis/offline"]
import numpy as np, pandas as pd, editfmt as E, longfiles as LF
from common import load as load1
rng = np.random.default_rng(0)
W1, S1, F1 = load1("14B")
st1 = {f: float(np.median([X[p]["attempts"][0]["input_tokens"] - F1.loc[p, "before_tokens"] - F1.loc[p, "instr_tokens"] for p in X]))
       for f, X in (("whole", W1), ("sr", S1))}
def ca(atts, st, w=1, cache=None):
    """Weighted cost of a list of attempts; with ``cache``, the static prefix of the first attempt costs ``cache``."""
    return sum((a["input_tokens"] - (1 - cache) * st if (cache is not None and i == 0) else a["input_tokens"]) + w * a["output_tokens"] for i, a in enumerate(atts))
SC = {"w1": dict(w=1), "w5": dict(w=5), "w5 cache": dict(w=5, cache=0.1)}
def load_half(shard):
    """Whole/sr rows, features and static prefixes of one half (long files, 14B)."""
    D = ROOT + f"/results/long/qwen2.5-coder-14b-4bit_L2000_{shard}/"
    tag = f"long_qwen2.5-coder-14b-4bit_L2000_{shard}"
    W = {r["pid"]: r for r in E.load_jsonl(D + tag + "_whole.jsonl")}; S = {r["pid"]: r for r in E.load_jsonl(D + tag + "_sr.jsonl")}
    F = pd.read_csv(D + "features_long.csv").set_index("pid")
    st = {f: float(np.median([X[p]["attempts"][0]["input_tokens"] - F.loc[p, "before_tokens"] - F.loc[p, "instr_tokens"] for p in X])) for f, X in (("whole", W), ("sr", S))}
    return W, S, F, st
H = {sh: load_half(sh) for sh in ("exploration", "confirmation")}
def items(shard):
    """One short and one long item per task of a half."""
    W, S, F, st = H[shard]; P = sorted(W); out = []
    for p in P:
        pc = p.split("@")[0] + "::descriptive"
        out.append({"task": p.split("@")[0], "kind": "short", "L": F1.loc[pc, "before_tokens"],
                    "whole": (W1[pc], st1["whole"], "passed"), "sr": (S1[pc], st1["sr"], "passed")})
        out.append({"task": p.split("@")[0], "kind": "long", "L": F.loc[p, "before_tokens"],
                    "whole": (W[p], st["whole"], "passed_strict"), "sr": (S[p], st["sr"], "passed_strict")})
    return out
def res(it, fmt, **kw):
    """(cost, success) of a format on an item."""
    r, st, key = it[fmt]; return ca(r["attempts"], st, **kw), int(r[key])
def policy(its, choose, **kw):
    """(total cost, successes, items) of a policy."""
    cs = [res(it, choose(it), **kw) for it in its]; return sum(c for c, _ in cs), sum(o for _, o in cs), len(cs)
def oracle(its, **kw):
    """(total cost, successes, items) of the per-item oracle."""
    cs = [min([res(it, "whole", **kw), res(it, "sr", **kw)], key=lambda x: (-x[1], x[0])) for it in its]
    return sum(c for c, _ in cs), sum(o for _, o in cs), len(cs)
POL = {"always whole": lambda it: "whole", "always sr": lambda it: "sr", f"threshold {TAU}": lambda it: "sr" if it["L"] >= TAU else "whole"}
for shard in ("confirmation", "exploration"):
    its = items(shard)
    print(f"\n=== {shard}: {len(its) // 2} tasks x (short + long)")
    for regime in ("short", "long", "mixture"):
        sub = its if regime == "mixture" else [i for i in its if i["kind"] == regime]
        for nm, kw in SC.items():
            base = policy(sub, POL["always whole"], **kw); bt = base[0] / base[1]
            o = oracle(sub, **kw); ot = o[0] / o[1]
            row = []
            for pn, ch in POL.items():
                c, s, n = policy(sub, ch, **kw); row.append(f"{pn} {s / n:.2f}/x{c / s / bt:.2f}")
            th = policy(sub, POL[f"threshold {TAU}"], **kw); R = (bt - th[0] / th[1]) / (bt - ot) if bt != ot else float("nan")
            print(f"  {regime:8s} {nm:9s} " + " | ".join(row) + f" | oracle {o[1] / o[2]:.2f}/x{ot / bt:.2f} | share recovered by the threshold {R:.2f}")
    # interval for the mixture: task bootstrap
    tasks = sorted({i["task"] for i in its})
    for nm, kw in SC.items():
        vals = []
        for _ in range(2000):
            bs = rng.choice(len(tasks), len(tasks)); sub = [i for k in bs for i in its if i["task"] == tasks[k]]
            b = policy(sub, POL["always whole"], **kw); t = policy(sub, POL[f"threshold {TAU}"], **kw)
            vals.append(((t[0] / t[1]) / (b[0] / b[1]), (t[1] - b[1]) / b[2]))
        v = np.array(vals)
        print(f"  mixture {nm:9s} threshold / whole file: cost x{np.median(v[:, 0]):.2f} [{np.percentile(v[:, 0], 2.5):.2f} ; {np.percentile(v[:, 0], 97.5):.2f}] ;"
              f" success difference {np.median(v[:, 1]) * 100:+.0f} points [{np.percentile(v[:, 1], 2.5) * 100:+.0f} ; {np.percentile(v[:, 1], 97.5) * 100:+.0f}] ; one-sided lower bound {np.percentile(v[:, 1], 5) * 100:+.0f}")
# ratio below 1 at w=1, confirmation
W, S, F, st = H["confirmation"]; P = sorted(W)
def tpr(X, ps, f, **kw): return sum(ca(X[p]["attempts"], st[f], **kw) for p in ps) / max(1, sum(X[p]["passed_strict"] for p in ps))
v = np.array([tpr(S, ps, "sr") / tpr(W, ps, "whole") for ps in ([P[i] for i in rng.choice(50, 50)] for _ in range(4000))])
print(f"\nconfirmation, w1: P(ratio >= 1) = {np.mean(v >= 1):.3f}")
# short -> long, confirmation
for nm, Xc, Xl in (("whole", W1, W), ("sr", S1, S)):
    import collections
    t = collections.Counter((int(Xc[p.split('@')[0] + '::descriptive']["passed"]), int(Xl[p]["passed_strict"])) for p in P)
    print(f"  {nm:8s} short {np.mean([Xc[p.split('@')[0] + '::descriptive']['passed'] for p in P]):.2f} -> long {np.mean([Xl[p]['passed_strict'] for p in P]):.2f} | correct->wrong {t[(1, 0)]}, wrong->correct {t[(0, 1)]}")
