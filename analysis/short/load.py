"""Shared loader of the short-file logs of Qwen2.5-Coder-7B (executed by the other scripts of this folder).

Defines ``E`` (editfmt), ``pd`` (pandas), ``W``/``S`` (whole/sr result rows), ``w``/``s`` (the same rows by
problem identifier) and ``F`` (task features).
"""
import os as _os
ROOT = _os.environ.get("EDITPLAN_ROOT") or _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys, json, collections
sys.path.insert(0, ROOT + "/src")
import editfmt as E
import pandas as pd
D = ROOT + "/results/short/qwen2.5-coder-7b-16bit/"
W = E.load_jsonl(D + "short_qwen2.5-coder-7b-16bit_whole.jsonl")
S = E.load_jsonl(D + "short_qwen2.5-coder-7b-16bit_sr.jsonl")
F = pd.read_csv(D + "features.csv").set_index("pid")
w = {r["pid"]: r for r in W}; s = {r["pid"]: r for r in S}
