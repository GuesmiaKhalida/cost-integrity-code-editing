"""Measured generation time of each format, from the outputs of the Kaggle notebooks.

The logs record tokens but not time; ``results/generation_times.csv`` transcribes the wall-clock generation times
printed by the notebooks of the runs whose executed notebook was kept (two NVIDIA T4 GPUs, batched greedy
decoding). Generations reused from the smoke test are excluded, and they are the same problems for both formats.
Reports the generation time of search/replace relative to the whole file, with and without retries.
"""
import os as _os
ROOT = _os.environ.get("EDITPLAN_ROOT") or _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import pandas as pd

T = pd.read_csv(ROOT + "/results/generation_times.csv")
for run, g in T.groupby("run", sort=False):
    w = g[g.format == "whole"].iloc[0]
    s = g[g.format == "sr"].iloc[0]
    tw, ts = w.seconds_first_attempt + w.seconds_retry, s.seconds_first_attempt + s.seconds_retry
    print(f"{run:46s} whole {tw / 60:6.1f} min | sr {ts / 60:6.1f} min (first attempts {s.seconds_first_attempt / 60:5.1f}, retries {s.seconds_retry / 60:5.1f}) | sr / whole x{ts / tw:.2f}, first attempts only x{s.seconds_first_attempt / w.seconds_first_attempt:.2f}")
