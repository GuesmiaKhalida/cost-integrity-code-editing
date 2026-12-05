"""Short-file results by instruction style (descriptive, lazy), all tasks. Writes ``outputs/by_style.csv``."""
import os as _os
ROOT = _os.environ.get("EDITPLAN_ROOT") or _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys
sys.path.insert(0, ROOT + "/analysis/offline")
from common import *
rows = []
for m in MODELS:
    W, S, F = load(m)
    for st in ("descriptive", "lazy"):
        P = [p for p in W if p.endswith("::" + st)]
        tw = sum(W[p]["total_tokens"] for p in P) / max(1, sum(W[p]["passed"] for p in P))
        ts = sum(S[p]["total_tokens"] for p in P) / max(1, sum(S[p]["passed"] for p in P))
        rows.append({"model": m, "style": st, "n": len(P), "pass whole file": round(np.mean([W[p]["passed"] for p in P]), 3),
                     "pass sr": round(np.mean([S[p]["passed"] for p in P]), 3),
                     "difference (points)": round(100 * (np.mean([S[p]["passed"] for p in P]) - np.mean([W[p]["passed"] for p in P])), 1),
                     "sr applied": round(np.mean([S[p]["applied"] for p in P]), 3), "TPR sr / whole file": round(ts / tw, 2)})
T = pd.DataFrame(rows); print(T.to_string(index=False)); T.to_csv(ROOT + "/outputs/by_style.csv", index=False)
