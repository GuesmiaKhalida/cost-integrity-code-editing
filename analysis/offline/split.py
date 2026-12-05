"""Exploration/confirmation split of the tasks, frozen before any analysis by half.

Rule:
- the unit is the task (both instruction styles stay together);
- tasks are sorted by the number of tokens of their `before` file (known before generation) and grouped in
  consecutive pairs;
- in each pair, the task with the smaller sha256("editplan-split-v1|<task>") goes to exploration;
- the remaining task (odd count) is placed according to the parity of its hash.
The 4 excluded tasks are not split. The same split applies to the long-file extension.
"""
import os as _os
ROOT = _os.environ.get("EDITPLAN_ROOT") or _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import hashlib, json, sys
sys.path.insert(0, ROOT + "/analysis/offline")
from common import *

SEED = "editplan-split-v1"
W, S, F = load("7B")
tasks = sorted({W[p]["task_id"] for p in W})
assert len(tasks) == 101
blen = {t: int(F.loc[f"{t}::descriptive", "before_tokens"]) for t in tasks}
h = lambda t: hashlib.sha256(f"{SEED}|{t}".encode()).hexdigest()
order = sorted(tasks, key=lambda t: (blen[t], t))
expl, conf = [], []
for i in range(0, len(order) - 1, 2):
    a, b = sorted(order[i:i + 2], key=h)
    expl.append(a); conf.append(b)
if len(order) % 2:
    t = order[-1]; (expl if int(h(t), 16) % 2 == 0 else conf).append(t)
out = {"seed": SEED, "rule": __doc__.strip(), "exploration": sorted(expl), "confirmation": sorted(conf)}
json.dump(out, open(SPLIT_PATH, "w"), indent=1, ensure_ascii=False)
print(len(expl), len(conf))
digest = hashlib.sha256(json.dumps([out["exploration"], out["confirmation"]]).encode()).hexdigest()
print("split fingerprint:", digest[:16])

# balance: features known before generation, then results (for information only, no redraw)
import numpy as np
def desc(ts):
    """Size and file-length summary of a list of tasks."""
    return {"tasks": len(ts), "before tokens (median)": float(np.median([blen[t] for t in ts])),
            "before tokens (mean)": round(float(np.mean([blen[t] for t in ts])), 1),
            "files >= 600 tokens": sum(blen[t] >= 600 for t in ts)}
print("exploration:", desc(expl)); print("confirmation:", desc(conf))
for m in MODELS:
    W, S, F = load(m)
    row = []
    for nm, ts in (("expl", expl), ("conf", conf)):
        P = [p for p in W if W[p]["task_id"] in set(ts)]
        row.append(f"{nm}: whole {np.mean([W[p]['passed'] for p in P]):.3f} sr {np.mean([S[p]['passed'] for p in P]):.3f}")
    print(m, " | ".join(row))
