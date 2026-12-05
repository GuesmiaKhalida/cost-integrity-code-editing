"""Shared helpers of the offline analyses of the short-file logs (imported by the other scripts of this folder)."""
import os as _os
ROOT = _os.environ.get("EDITPLAN_ROOT") or _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys, glob, json, hashlib, difflib, re
sys.path.insert(0, ROOT + "/src")
import numpy as np, pandas as pd
import editfmt as E

MODELS = {
    "1.5B": ROOT + "/results/short/qwen2.5-coder-1.5b-16bit/",
    "3B": ROOT + "/results/short/qwen2.5-coder-3b-16bit/",
    "7B": ROOT + "/results/short/qwen2.5-coder-7b-16bit/",
    "14B": ROOT + "/results/short/qwen2.5-coder-14b-4bit/",
}
pq = pd.read_parquet(ROOT + "/data/canitedit/test-00000-of-00001.parquet")
PB = {p["pid"]: p for p in E.canitedit_rows_to_problems(pq.to_dict("records"))}
SPLIT_PATH = ROOT + "/data/split.json"

def load(name):
    """Whole/sr result rows (by problem) and features of one model."""
    return load_dir(MODELS[name])

def load_dir(d):
    """Whole/sr result rows (by problem) and features of the short-file run in directory ``d``."""
    d = d.rstrip("/") + "/"
    pick = lambda suf: [f for f in glob.glob(d + "*" + suf) if not f.split("/")[-1].startswith("smoke_")]
    fw, fs = pick("_whole.jsonl"), pick("_sr.jsonl")
    assert len(fw) == 1 and len(fs) == 1, (fw, fs)
    W = {r["pid"]: r for r in E.load_jsonl(fw[0])}
    S = {r["pid"]: r for r in E.load_jsonl(fs[0])}
    assert len(W) == len(S) == 202, (len(W), len(S))
    F = pd.read_csv(d + "features.csv").set_index("pid")
    return W, S, F

def split():
    """The frozen exploration/confirmation split."""
    return json.load(open(SPLIT_PATH))

def half(P, which):
    """Problems of one half (``"exploration"`` or ``"confirmation"``)."""
    sp = split(); keep = set(sp[which])
    return [p for p in P if p.split("::")[0] in keep]

norm = lambda t: [l.rstrip() for l in E.to_lines(t) if l.strip()]
def regions(a, b):
    """Changed regions (i1, i2, j1, j2) between two lists of lines."""
    return [(i1, i2, j1, j2) for tag, i1, i2, j1, j2 in
            difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if tag != "equal"]
def overlaps(r, g, tol=1):
    """True if region r overlaps region g within ``tol`` lines (coordinates of the original file)."""
    return r[0] <= g[1] + tol and r[1] >= g[0] - tol
def complete(pid, code, tol=1):
    """True if ``code`` touches every region changed by the reference solution."""
    b = norm(PB[pid]["before"]); g = regions(b, norm(PB[pid]["after"])); m = regions(b, norm(code))
    return all(any(overlaps(mi, gi, tol) for mi in m) for gi in g) if g else True
