"""Sensitivity analyses of the confirmatory results and of the calibration rule (requested in review).

1. Holm's correction across all models: the 16 confirmatory hypotheses of Qwen2.5-Coder-14B, Granite-4.1-8B,
   Seed-Coder-8B and Mellum2-12B (strict criterion) as one family, instead of one family per model. A bootstrap
   p-value of 0 is replaced by its upper bound 1/8000.
2. The confirmatory tests of each model under the strict, tolerant and test-only criteria side by side.
3. Threshold of Algorithm 1 for each model under other decision parameters: cost ratio at most 0.7, 0.8 or 0.9,
   success loss at most 3, 5 or 7 points, with the levels used when the threshold was frozen and, for the 14B
   model, with all measured levels (500, 1,000 and 2,000 tokens).

Inputs: outputs/tolerant_sensitivity.csv (14B, produced by tolerant_sensitivity.py) and
outputs/confirmation_<model>.csv (produced by confirmation_new_model.py).

usage: python3 analysis/long/review_sensitivity.py
Output: outputs/review_sensitivity.csv
"""
import os as _os
import sys
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import pandas as pd
from planner_common import ROOT, load_items, calibrate_levels, fmt_tau

NEW = ["Granite-8B", "Seed-Coder-8B", "Mellum2-12B"]
HYP = ["H-cost", "H-integrity", "H-rule", "H-sr-long"]
P_FLOOR = 1 / 8000


def load_tests():
    """Rows (model, criterion, hypothesis, estimate, p) of the confirmatory tests of the four models."""
    rows = []
    t = pd.read_csv(ROOT + "/outputs/tolerant_sensitivity.csv")
    for _, r in t[t.quantity.isin(HYP)].iterrows():
        rows.append(dict(model="14B", criterion=r.criterion, hypothesis=r.quantity, estimate=r.estimate, low=r.low, high=r.high, p=r.p))
    for m in NEW:
        c = pd.read_csv(f"{ROOT}/outputs/confirmation_{m}.csv")
        for _, r in c[c.quantity.isin(HYP)].iterrows():
            rows.append(dict(model=m, criterion=r.criterion, hypothesis=r.quantity, estimate=r.estimate, low=r.low, high=r.high, p=r.p))
    D = pd.DataFrame(rows)
    D["p_used"] = D.p.clip(lower=P_FLOOR)
    return D


def holm(ps):
    """Holm step-down at level 0.05; returns (threshold, rejected) per index, in the input order."""
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out, stop = {}, False
    for rank, i in enumerate(order):
        thr = 0.05 / (len(ps) - rank)
        rej = (not stop) and ps[i] <= thr
        stop = stop or not rej
        out[i] = (thr, rej)
    return [out[i] for i in range(len(ps))]


def main():
    D = load_tests()
    out = []
    print("=== 1. Holm's correction across the four models (strict criterion, 16 hypotheses)")
    S = D[D.criterion == "strict"].reset_index(drop=True)
    within = {}
    for m, g in S.groupby("model"):
        for i, (thr, rej) in zip(g.index, holm(list(g.p_used))):
            within[i] = rej
    for i, (thr, rej) in enumerate(holm(list(S.p_used))):
        r = S.loc[i]
        print(f"  {r.model:14s} {r.hypothesis:12s} p = {r.p_used:.6f} ; across-model Holm threshold {thr:.5f} -> "
              f"{'confirmed' if rej else 'not confirmed'} (within-model: {'confirmed' if within[i] else 'not confirmed'})")
        out.append(dict(part="holm_all_models", model=r.model, hypothesis=r.hypothesis, p=r.p_used, threshold=thr,
                        confirmed_across=rej, confirmed_within=within[i]))
    print("\n=== 2. Confirmatory tests under the three criteria (estimate ; p)")
    for m in ["14B"] + NEW:
        for h in HYP:
            line = f"  {m:14s} {h:12s}"
            for crit in ("strict", "tolerant", "tests"):
                g = D[(D.model == m) & (D.hypothesis == h) & (D.criterion == crit)]
                if len(g):
                    r = g.iloc[0]
                    line += f" | {crit}: {r.estimate:+.3f} ; p = {r.p_used:.4f}"
                    out.append(dict(part="criteria", model=m, hypothesis=h, criterion=crit, estimate=r.estimate, p=r.p_used))
                else:
                    line += f" | {crit}: -"
            print(line)
    print("\n=== 3. Threshold of Algorithm 1 under other decision parameters (strict criterion, equal prices, logged retry)")
    settings = [("14B", (2000,), "short + 2,000 (frozen)"), ("14B", (500, 1000, 2000), "short + 500 + 1,000 + 2,000"),
                ("7B", (2000,), "short + 2,000"), ("DeepSeek-6.7B", (2000,), "short + 2,000"), ("Granite-8B", (2000,), "short + 2,000"),
                ("Seed-Coder-8B", (2000,), "short + 2,000"), ("Mellum2-12B", (2000,), "short + 2,000")]
    for model, levels, name in settings:
        items = load_items(model, "exploration", levels=levels)
        cells = []
        for ratio in (0.7, 0.8, 0.9):
            for margin in (0.03, 0.05, 0.07):
                tau, _ = calibrate_levels(items, crit="strict", margin=margin, max_ratio=ratio, w=1)
                cells.append(f"{ratio}/{int(margin * 100)}:{fmt_tau(tau)}")
                out.append(dict(part="threshold_grid", model=model, levels=name, max_ratio=ratio, margin=margin, threshold=fmt_tau(tau)))
        print(f"  {model:14s} {name:28s} " + "  ".join(cells))
    _os.makedirs(ROOT + "/outputs", exist_ok=True)
    pd.DataFrame(out).to_csv(ROOT + "/outputs/review_sensitivity.csv", index=False)


if __name__ == "__main__":
    main()
