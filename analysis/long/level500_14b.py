"""14B (4-bit): does a level of about 500 tokens move the threshold of Algorithm 1? (exploratory)

The cost model fitted on short and 2,000-token files predicts that, when output tokens cost five times as much as
input tokens, search/replace should already pay off on files of about 430 to 510 tokens
(``cost_model_threshold.py``). This script tests that prediction with the level of about 500 tokens
(``data/canitedit_long_L500.jsonl``, median about 700 tokens), logged on both halves of the split.

1. Exploration half: Algorithm 1 with the levels used when the threshold was frozen (short, 1,000, 2,000 tokens)
   and with the 500-token level added, in each price scenario, under the strict and the test-only criterion.
2. Both halves: per-level table (cost ratio and success difference of search/replace against rewriting).
3. Confirmation half, all four lengths: cost per solved task and success of the threshold plan for each candidate
   threshold of the grid up to 2,000 tokens, relative to always rewriting, with task-bootstrap intervals.

The frozen threshold of the 14B (1,000 tokens) and the confirmatory tests are not changed by this analysis.

usage: python3 analysis/long/level500_14b.py
Output: outputs/level500_14b.csv
"""
import os as _os
import sys
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import numpy as np, pandas as pd
from planner_common import ROOT, SCENARIOS, load_items, calibrate_levels, evaluate, threshold_plan, boot_samples, fmt_tau

LEVELS_FROZEN = (1000, 2000)
LEVELS_ALL = (500, 1000, 2000)
CANDIDATES = [0, 250, 500, 750, 1000, 1250, 1500, 1750, 2000]


def level_line(table):
    """One line per level table: cost ratio, success difference and decision of each level."""
    return " ; ".join(f"{r['level']} x{r['ratio']:.2f} {r['diff'] * 100:+.0f} pts{' *' if r['favours'] else ''}" for r in table)


def main():
    rows = []
    print("=== 1. Algorithm 1 on the exploration half (* = the level favours search/replace)")
    expl = {lv: load_items("14B", "exploration", levels=lv) for lv in (LEVELS_FROZEN, LEVELS_ALL)}
    longest_short = max(i["L"] for i in expl[LEVELS_ALL] if i["kind"] == "short")
    print(f"  longest short file of the exploration half: {longest_short:.0f} tokens; "
          f"500-token level: {min(i['L'] for i in expl[LEVELS_ALL] if i['kind'] == 'L500'):.0f} to "
          f"{max(i['L'] for i in expl[LEVELS_ALL] if i['kind'] == 'L500'):.0f} tokens")
    for crit in ("strict", "tests"):
        for sc, kw in SCENARIOS.items():
            for lv, items in expl.items():
                tau, table = calibrate_levels(items, fallback=False, crit=crit, **kw)
                name = "short + " + " + ".join(str(x) for x in lv)
                print(f"  {crit:6s} {sc:8s} {name:22s} threshold {fmt_tau(tau):>6s} | {level_line(table)}")
                rows.append(dict(part="algorithm1_exploration", criterion=crit, scenario=sc, levels=name, threshold=fmt_tau(tau)))
    print("\n=== 2. Per-level table, strict criterion, logged retry")
    for half in ("exploration", "confirmation"):
        items = load_items("14B", half, levels=LEVELS_ALL)
        for sc, kw in SCENARIOS.items():
            _, table = calibrate_levels(items, fallback=False, crit="strict", **kw)
            print(f"  {half:12s} {sc:8s} {level_line(table)}")
            for r in table:
                rows.append(dict(part="levels", half=half, criterion="strict", scenario=sc, level=r["level"],
                                 cost_ratio=round(r["ratio"], 4), success_difference=round(r["diff"], 4), favours=r["favours"]))
    print("\n=== 3. Confirmation half, four lengths: threshold plan against always rewriting (strict, logged retry)")
    conf = load_items("14B", "confirmation", levels=LEVELS_ALL)
    samples = boot_samples(conf, n=2000, seed=0)
    for sc, kw in SCENARIOS.items():
        base = evaluate(conf, lambda i: False, crit="strict", **kw)
        for tau in CANDIDATES:
            plan = threshold_plan(tau)
            c, s = evaluate(conf, plan, crit="strict", **kw)
            rat, dif = [], []
            for b in samples:
                cb, sb = evaluate(b, lambda i: False, crit="strict", **kw)
                cp, sp = evaluate(b, plan, crit="strict", **kw)
                rat.append(cp / cb); dif.append(sp - sb)
            lo, hi = np.percentile(rat, [2.5, 97.5]); dlo = np.percentile(dif, 5)
            routed = sum(plan(i) for i in conf)
            print(f"  {sc:8s} threshold {tau:5d}: routed {routed:3d}/{len(conf)} | cost x{c / base[0]:.2f} [{lo:.2f} ; {hi:.2f}]"
                  f" | success {s:.3f} vs {base[1]:.3f} ({(s - base[1]) * 100:+.1f} points, one-sided 95% lower bound {dlo * 100:+.1f})")
            rows.append(dict(part="confirmation_plans", half="confirmation", criterion="strict", scenario=sc, threshold=tau, routed=routed,
                             cost_ratio=round(c / base[0], 4), ci_low=round(lo, 4), ci_high=round(hi, 4),
                             success=round(s, 4), success_rewrite=round(base[1], 4), lower_bound_difference=round(dlo, 4)))
    _os.makedirs(ROOT + "/outputs", exist_ok=True)
    pd.DataFrame(rows).to_csv(ROOT + "/outputs/level500_14b.csv", index=False)


if __name__ == "__main__":
    main()
