"""Algorithm 1 reproduces the six thresholds recorded in docs/chronology.md from the logged runs.

Setting of the frozen thresholds: strict criterion, equal prices (w = 1), search/replace with the logged retry,
short files and the 2,000-token level of the exploration half.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "analysis", "long"))
from planner_common import load_items, calibrate_levels, fmt_tau

FROZEN = {"14B": "1000", "7B": "never", "DeepSeek-6.7B": "never", "Granite-8B": "1000", "Seed-Coder-8B": "1250", "Mellum2-12B": "1500"}

for model, expected in FROZEN.items():
    tau, _ = calibrate_levels(load_items(model, "exploration", levels=(2000,)), crit="strict", w=1)
    assert fmt_tau(tau) == expected, (model, fmt_tau(tau), expected)
    print(f"{model:14s} threshold {fmt_tau(tau):>6s} (recorded {expected})")
print("all thresholds reproduced")
