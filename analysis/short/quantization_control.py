"""Short files: quantization control, Qwen2.5-Coder-7B in 16-bit and in 4-bit (NF4) precision.

The 14B model can only be run in 4 bits on two T4 GPUs, so its differences from the smaller 16-bit models mix the
effect of size with that of quantization. Running the 7B model in 4 bits as well, with the same prompts, revision,
batch size and decoding, separates the two: if quantization alone changed reliability, the 4-bit 7B model would
differ from its 16-bit version. For each format, the script compares the two precisions on the same 202 problems
(pass@1, application of the first attempt, exact McNemar tests, task-bootstrap intervals of the differences) and
reports the cost per solved task of search/replace relative to whole-file rewriting, with the 14B model (4-bit)
for reference.

Output: outputs/quantization_control.csv
"""
import os as _os
ROOT = _os.environ.get("EDITPLAN_ROOT") or _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys
sys.path[:0] = [ROOT + "/src", ROOT + "/analysis/offline"]
from math import comb
import numpy as np, pandas as pd
from common import load_dir

RUNS = {"7B, 16-bit": "qwen2.5-coder-7b-16bit", "7B, 4-bit": "qwen2.5-coder-7b-4bit", "14B, 4-bit": "qwen2.5-coder-14b-4bit"}
B = 4000


def mcnemar(b, c):
    """Exact two-sided McNemar p-value for ``b`` and ``c`` discordant pairs."""
    n = b + c
    return 1.0 if n == 0 else min(1, 2 * sum(comb(n, k) for k in range(0, min(b, c) + 1)) / 2 ** n)


def cost(r):
    """Total tokens of all attempts of one answer (input + output, equal prices)."""
    return sum(a["input_tokens"] + a["output_tokens"] for a in r["attempts"])


def cost_per_solved(X, ps):
    """Cost per solved problem of one format over problems ``ps``."""
    return sum(cost(X[p]) for p in ps) / max(1, sum(X[p]["passed"] for p in ps))


def main():
    data = {k: load_dir(f"{ROOT}/results/short/{v}") for k, v in RUNS.items()}
    P = sorted(data["7B, 16-bit"][0])
    assert all(sorted(d[0]) == P for d in data.values())
    tasks = sorted({p.split("::")[0] for p in P})
    by_task = {t: [p for p in P if p.split("::")[0] == t] for t in tasks}
    rng = np.random.default_rng(0)
    boots = [[p for k in rng.choice(len(tasks), len(tasks)) for p in by_task[tasks[k]]] for _ in range(B)]
    rows = []
    print("=== Per run (202 problems)")
    for name, (W, S, _) in data.items():
        ratio = cost_per_solved(S, P) / cost_per_solved(W, P)
        v = [cost_per_solved(S, b) / cost_per_solved(W, b) for b in boots]
        lo, hi = np.percentile(v, [2.5, 97.5])
        r = dict(run=name, pass_whole=np.mean([W[p]["passed"] for p in P]), pass_sr=np.mean([S[p]["passed"] for p in P]),
                 sr_applied_first=np.mean([S[p]["applied_first"] for p in P]),
                 cost_ratio_sr_whole=ratio, cost_ratio_low=lo, cost_ratio_high=hi)
        rows.append(r)
        print(f"  {name:11s} pass@1 whole {r['pass_whole']:.3f}, sr {r['pass_sr']:.3f} | sr applied at first attempt {r['sr_applied_first']:.1%}"
              f" | cost per solved task sr / whole x{ratio:.2f} [{lo:.2f}, {hi:.2f}]")
    print("\n=== 7B: 4-bit minus 16-bit, same problems")
    (W16, S16, _), (W4, S4, _) = data["7B, 16-bit"], data["7B, 4-bit"]
    for label, X16, X4, key in (("whole, pass@1", W16, W4, "passed"), ("sr, pass@1", S16, S4, "passed"),
                                ("sr, applied at first attempt", S16, S4, "applied_first")):
        d = np.mean([int(X4[p][key]) - int(X16[p][key]) for p in P])
        v = [np.mean([int(X4[p][key]) - int(X16[p][key]) for p in b]) for b in boots]
        lo, hi = np.percentile(v, [2.5, 97.5])
        b_ = sum(bool(X16[p][key]) and not bool(X4[p][key]) for p in P)
        c_ = sum(bool(X4[p][key]) and not bool(X16[p][key]) for p in P)
        pv = mcnemar(b_, c_)
        same = sum(bool(X16[p][key]) == bool(X4[p][key]) for p in P)
        print(f"  {label:30s} {d * 100:+.1f} points [{lo * 100:+.1f}, {hi * 100:+.1f}] | 16-bit only {b_}, 4-bit only {c_}, p = {pv:.2f}"
              f" | same outcome on {same} of {len(P)}")
        rows.append(dict(run="7B, 4-bit minus 16-bit", quantity=label, difference=d, low=lo, high=hi,
                         only_16bit=b_, only_4bit=c_, p=pv, same_outcome=same))
    v = [(cost_per_solved(S4, b) / cost_per_solved(W4, b)) / (cost_per_solved(S16, b) / cost_per_solved(W16, b)) for b in boots]
    est = (cost_per_solved(S4, P) / cost_per_solved(W4, P)) / (cost_per_solved(S16, P) / cost_per_solved(W16, P))
    lo, hi = np.percentile(v, [2.5, 97.5])
    print(f"  cost ratio sr / whole, 4-bit over 16-bit: x{est:.2f} [{lo:.2f}, {hi:.2f}]")
    rows.append(dict(run="7B, 4-bit over 16-bit", quantity="cost ratio sr/whole", difference=est, low=lo, high=hi))
    _os.makedirs(ROOT + "/outputs", exist_ok=True)
    pd.DataFrame(rows).to_csv(ROOT + "/outputs/quantization_control.csv", index=False)


if __name__ == "__main__":
    main()
