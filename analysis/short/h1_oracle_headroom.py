"""Short files, Qwen2.5-Coder-7B: headroom of a per-problem oracle over always rewriting the whole file (H1).

Two oracles: the cheapest format among those that pass (``oracle_tpr``), and the cheapest format among those
at least as correct as the whole file on the problem (``oracle_iso``). Gains are reported on the cost per solved
task (TPR) and on the mean cost, for cost = input + w x output with w = 1 and 5, with task-bootstrap intervals.
"""
import os as _os
ROOT = _os.environ.get("EDITPLAN_ROOT") or _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
exec(open(ROOT + "/analysis/short/load.py").read())
import numpy as np
rng = np.random.default_rng(0)
P = sorted(w)
task = {p: w[p]["task_id"] for p in P}
def cost(r, wt=1.0):
    """Weighted cost of a logged result."""
    return r["input_tokens"] + wt * r["output_tokens"]
def policies(wt):
    """(cost, passed) per problem for each policy."""
    out = {}
    for p in P:
        W_, S_ = w[p], s[p]
        cw, cs = cost(W_, wt), cost(S_, wt)
        out.setdefault("always_whole", {})[p] = (cw, W_["passed"])
        out.setdefault("always_sr", {})[p] = (cs, S_["passed"])
        # oracle: the cheapest format among those that pass
        ok = [(c, t) for c, t in ((cw, W_["passed"]), (cs, S_["passed"])) if t]
        out.setdefault("oracle_tpr", {})[p] = min(ok) if ok else min((cw, False), (cs, False))
        # oracle at equal correctness: the cheapest format among those at least as correct as whole on this problem
        cand = [(cw, W_["passed"])] + ([(cs, S_["passed"])] if S_["passed"] >= W_["passed"] else [])
        out.setdefault("oracle_iso", {})[p] = min(cand, key=lambda x: x[0])
    return out
def tpr(d, keys):
    """Cost per solved task."""
    c = sum(d[k][0] for k in keys); n = sum(d[k][1] for k in keys); return c / max(n, 1)
def boot(fn, B=2000):
    """95% interval of ``fn`` by resampling tasks."""
    tasks = sorted(set(task.values())); by = {t: [p for p in P if task[p] == t] for t in tasks}
    vals = []
    for _ in range(B):
        ks = [p for i in rng.integers(0, len(tasks), len(tasks)) for p in by[tasks[i]]]
        vals.append(fn(ks))
    return np.percentile(vals, [2.5, 97.5])
for wt in (1.0, 5.0):
    pol = policies(wt)
    print(f"\n=== cost = input + {wt:g} x output ===")
    for name, d in pol.items():
        acc = np.mean([d[p][1] for p in P]); mc = np.mean([d[p][0] for p in P])
        print(f"{name:14s} pass@1={acc:.3f}  mean cost={mc:8.1f}  TPR={tpr(d, P):8.1f}")
    for o in ("oracle_tpr", "oracle_iso"):
        G = lambda ks, o=o: 1 - tpr(pol[o], ks) / tpr(pol["always_whole"], ks)
        lo, hi = boot(G)
        Gm = lambda ks, o=o: 1 - np.mean([pol[o][k][0] for k in ks]) / np.mean([pol["always_whole"][k][0] for k in ks])
        lo2, hi2 = boot(Gm)
        print(f"G({o}) on TPR = {G(P):.3f} [{lo:.3f}, {hi:.3f}] ; on mean cost = {Gm(P):.3f} [{lo2:.3f}, {hi2:.3f}]")
