"""Checks of the long-file extension (data/canitedit_long.jsonl).

* Both versions of every record parse; the reference blocks rebuild the long reference solution exactly.
* The surrounding code is intact in the long ``before`` and ``after`` programs, and the integrity check
  detects a deleted piece.
* Tests: the long programs pass or fail exactly like the original ones, in the same environment.
"""
import os as _os
ROOT = _os.environ.get("EDITPLAN_ROOT") or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys, json, collections, ast
sys.path.insert(0, ROOT + "/src")
import editfmt as E, longfiles as LF
import pandas as pd
R = [json.loads(l) for l in open(ROOT + "/data/canitedit_long.jsonl")]
orig = {r["full_name"]: r for r in pd.read_parquet(ROOT + "/data/canitedit/test-00000-of-00001.parquet").to_dict("records")}
bad = collections.Counter()
for r in R:
    for k in ("before", "after"):
        try: ast.parse(r[k])
        except SyntaxError: bad[f"syntax_{k}"] += 1
    g = E.gold_sr_blocks(r["before"], r["after"])
    res, err, _ = E.apply_sr(r["before"], g, "strict")
    if err or res != E.from_lines(E.to_lines(r["after"])): bad["reference_sr"] += 1
    if not LF.padding_intact(r["after"], r["padding"]) or not LF.padding_intact(r["before"], r["padding"]): bad["reference_integrity"] += 1
    # a deleted piece must be detected
    if r["padding"]:
        mutated = r["after"].replace(r["padding"][0].strip("\n"), "")
        if LF.padding_intact(mutated, r["padding"]): bad["integrity_not_detected"] += 1
print("anomalies:", dict(bad) or "none", "in", len(R), "records")
# tests: long version against original version, in the same environment
items_long = [(r["after"], r["tests"]) for r in R] + [(r["before"], r["tests"]) for r in R]
items_orig = [(orig[r["task_id"]]["after"], r["tests"]) for r in R] + [(orig[r["task_id"]]["before"], r["tests"]) for r in R]
rl = E.run_many(items_long, timeout=60); ro = E.run_many(items_orig, timeout=60)
n = len(R)
diff = [(i, R[i % n]["full_name"], "after" if i < n else "before", ro[i]["status"], rl[i]["status"]) for i in range(2 * n) if (ro[i]["status"] == "pass") != (rl[i]["status"] == "pass")]
print("references: long after passes", sum(x["status"] == "pass" for x in rl[:n]), "/", n, "(original:", sum(x["status"] == "pass" for x in ro[:n]), ") ; long before passes", sum(x["status"] == "pass" for x in rl[n:]), "(original:", sum(x["status"] == "pass" for x in ro[n:]), ")")
print("disagreements long / original:", diff[:10], "... total", len(diff))
print("median test time (s): long", sorted(x["seconds"] for x in rl[:n])[n // 2], "original", sorted(x["seconds"] for x in ro[:n])[n // 2])
