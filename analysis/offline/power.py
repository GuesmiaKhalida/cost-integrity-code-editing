"""Power of the non-inferiority test of the adaptive rule on the confirmation half.

A planner sends a fraction f of the problems to search/replace and the rest to whole-file rewriting. The
correctness difference planner - whole file is then the mean of d_p = S_p - W_p over the routed problems, 0
elsewhere. Its standard error on the confirmation half is estimated by a task bootstrap, with the discordances
observed at each model size, and gives the non-inferiority margin detectable with 80% power (one-sided alpha 5%):
epsilon = -Delta_true + (z_0.95 + z_0.80) * SE.
"""
import os as _os
ROOT = _os.environ.get("EDITPLAN_ROOT") or _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys
sys.path.insert(0, ROOT + "/analysis/offline")
from common import *
rng = np.random.default_rng(1)
Z = 1.6449 + 0.8416
sp = split(); conf = set(sp["confirmation"])
print("confirmation half:", len(conf), "tasks")
for m in ("7B", "14B"):
    W, S, F = load(m)
    P = [p for p in W if W[p]["task_id"] in conf]
    d = {p: int(S[p]["passed"]) - int(W[p]["passed"]) for p in P}
    b = sum(v == -1 for v in d.values()); c = sum(v == 1 for v in d.values())
    print(f"\n{m}: {len(P)} problems ; whole file only correct {b}, sr only correct {c} ; discordance {(b + c) / len(P):.1%}")
    tasks = sorted({W[p]["task_id"] for p in P}); by = {t: [p for p in P if W[p]["task_id"] == t] for t in tasks}
    for f in (0.2, 0.3, 0.5):
        ses = []
        for _ in range(300):
            R = set(rng.choice(P, size=int(round(f * len(P))), replace=False))
            dd = {p: (d[p] if p in R else 0) for p in P}
            # task bootstrap
            bs = []
            for _ in range(300):
                ks = [p for i in rng.integers(0, len(tasks), len(tasks)) for p in by[tasks[i]]]
                bs.append(np.mean([dd[k] for k in ks]))
            ses.append(np.std(bs))
        se = float(np.mean(ses))
        print(f"  f = {f:.0%}: SE = {se * 100:.1f} points ; detectable margin if the true difference is zero: {Z * se * 100:.1f} points ; "
              f"with 50% more problems (2,000-token level): ~{Z * se / np.sqrt(1.5) * 100:.1f} points")
