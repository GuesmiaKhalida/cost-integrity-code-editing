"""Threshold of a new model, computed by Algorithm 1 on its exploration half before its confirmation half is read.

The rule recorded in ``docs/chronology.md`` on 24 November fixes the setting: strict criterion on long files,
equal token prices (w = 1), search/replace with the logged retry, the short files and the 2,000-token level of the
exploration half, the decision criteria of the long-file study (cost ratio at most 0.8, loss of success at most 5
points) and the 250-token grid. The other price scenarios, the test-only criterion and the fallback variant are
reported for information and do not change the frozen threshold.

usage: python3 analysis/long/freeze_threshold.py <model key of planner_common.MODELS>
Output: outputs/threshold_<model>.json
"""
import os as _os
import sys, json
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from planner_common import ROOT, MODELS, SCENARIOS, load_items, calibrate_levels, fmt_tau


def main(model):
    items = load_items(model, "exploration")
    kinds = sorted({i["kind"] for i in items})
    print(f"=== {model}, exploration half: {len(items)} items ({', '.join(f'{k}: {sum(i['kind'] == k for i in items)}' for k in kinds)})")
    tau, table = calibrate_levels(items, fallback=False, crit="strict", w=1)
    print(f"Frozen setting (strict, w = 1, logged retry): threshold = {fmt_tau(tau)}")
    for r in table:
        print(f"  level {r['level']:6s} cost ratio search/replace / rewrite x{r['ratio']:.2f}, success difference "
              f"{r['diff'] * 100:+.1f} points -> {'favours' if r['favours'] else 'does not favour'} search/replace")
    info = {}
    print("For information (not used to freeze the threshold):")
    for crit in ("strict", "tests"):
        for fallback in (False, True):
            for sc, kw in SCENARIOS.items():
                t, tab = calibrate_levels(items, fallback=fallback, crit=crit, **kw)
                key = f"{crit}, {sc}, {'fallback' if fallback else 'retry'}"
                info[key] = dict(threshold=fmt_tau(t), levels=[{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in tab])
                print(f"  {key:28s} threshold {fmt_tau(t):>6s} | " + " ; ".join(f"{r['level']} x{r['ratio']:.2f} {r['diff'] * 100:+.0f} pts" for r in tab))
    out = dict(model=model, frozen_setting="strict, w = 1, logged retry", threshold=fmt_tau(tau),
               levels=[{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in table], information=info)
    _os.makedirs(ROOT + "/outputs", exist_ok=True)
    with open(f"{ROOT}/outputs/threshold_{model}.json", "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main(sys.argv[1])
