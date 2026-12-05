"""Paired tests that respect the task as unit of analysis (sensitivity analysis of the exact McNemar tests).

The exact McNemar tests of the paper treat paired answers as independent. Two answers of the same task are not:
on short files, the descriptive and lazy instructions of a task share its code and tests; in the confirmatory test
of H-integrity, the 1,000- and 2,000-token versions of a task share its target code, instruction and tests. This
script repeats these comparisons with the task as unit:
  * an exact McNemar test at each long-file level separately (50 tasks, one answer per task);
  * a task-level sign-flip randomization test: for each task, the difference between the two formats is summed
    over its answers, and the signs of the task sums are flipped at random (two-sided, 200,000 draws).
It covers H-integrity on the confirmation set of Qwen2.5-Coder-14B (strict and tolerant intactness, all answers and
applied search/replace answers only) and the short-file comparison of pass@1 between the two formats for every
model run on short files.

Output: outputs/clustered_tests.csv
"""
import os as _os
ROOT = _os.environ.get("EDITPLAN_ROOT") or _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys
sys.path[:0] = [ROOT + "/src", ROOT + "/analysis/offline", ROOT + "/analysis/long"]
from math import comb
import numpy as np, pandas as pd, editfmt as E, longfiles as LF
from common import load_dir
from tolerant_sensitivity import long_outcomes

DRAWS = 200_000
SHORT_RUNS = ["qwen2.5-coder-1.5b-16bit", "qwen2.5-coder-3b-16bit", "qwen2.5-coder-7b-16bit", "qwen2.5-coder-7b-4bit",
              "qwen2.5-coder-14b-4bit", "deepseek-coder-6.7b-16bit", "granite-4.1-8b-16bit",
              "seed-coder-8b-16bit", "mellum2-12b-a2.5b-16bit"]


def mcnemar(b, c):
    """Exact two-sided McNemar p-value for ``b`` and ``c`` discordant pairs."""
    n = b + c
    return 1.0 if n == 0 else min(1, 2 * sum(comb(n, k) for k in range(0, min(b, c) + 1)) / 2 ** n)


def sign_flip(task_sums, rng):
    """Two-sided p-value of the task-level sign-flip randomization test of a zero mean difference."""
    d = np.array([v for v in task_sums if v != 0], dtype=float)
    if len(d) == 0:
        return 1.0
    obs = abs(d.sum())
    signs = rng.choice([-1.0, 1.0], size=(DRAWS, len(d)))
    return float((np.abs(signs @ d) >= obs - 1e-12).mean())


def integrity_rows(rng):
    """H-integrity on the confirmation set of the 14B model, by level and with the task as unit."""
    rows = []
    pairs = {}
    for level in (1000, 2000):
        d = ROOT + f"/results/long/qwen2.5-coder-14b-4bit_L{level}_confirmation"
        tag = f"long_qwen2.5-coder-14b-4bit_L{level}_confirmation"
        W = {r["pid"]: r for r in E.load_jsonl(f"{d}/{tag}_whole.jsonl")}
        S = {r["pid"]: r for r in E.load_jsonl(f"{d}/{tag}_sr.jsonl")}
        PR = {p["pid"]: p for p in LF.select_shard(LF.load_long(ROOT + "/data/canitedit_long.jsonl", levels=[level]), "confirmation")}
        for p in W:
            ow, os_ = long_outcomes(W[p], PR[p]["padding"]), long_outcomes(S[p], PR[p]["padding"])
            pairs[(p.split("@")[0], level)] = (ow["intact"], os_["intact"], S[p]["final_code"] is not None)
    tasks = sorted({t for t, _ in pairs})
    for crit in ("strict", "tolerant"):
        for scope in ("all answers", "applied search/replace answers"):
            keep = {k: v for k, v in pairs.items() if scope == "all answers" or v[2]}
            for level in (1000, 2000, "both"):
                sub = {k: v for k, v in keep.items() if level == "both" or k[1] == level}
                b = sum(w[crit] and not s[crit] for w, s, _ in sub.values())
                c = sum(s[crit] and not w[crit] for w, s, _ in sub.values())
                row = dict(test="H-integrity, 14B confirmation", criterion=crit, scope=scope, level=str(level),
                           answers=len(sub), whole_only_intact=b, sr_only_intact=c, mcnemar_p=mcnemar(b, c))
                if level == "both":
                    sums = [sum(int(s[crit]) - int(w[crit]) for (t, _), (w, s, _) in sub.items() if t == task) for task in tasks]
                    row["task_sign_flip_p"] = sign_flip(sums, rng)
                rows.append(row)
                print(f"  H-integrity {crit:8s} {scope:31s} level {str(level):5s}: {len(sub):3d} answers, whole only intact {b:2d}, "
                      f"sr only intact {c:2d}, McNemar p = {mcnemar(b, c):.4f}"
                      + (f", task sign-flip p = {row['task_sign_flip_p']:.4f}" if "task_sign_flip_p" in row else ""))
    return rows


def short_rows(rng):
    """Short files: pass@1 of whole-file rewriting against search/replace, problems and tasks as units."""
    rows = []
    for run in SHORT_RUNS:
        W, S, _ = load_dir(f"{ROOT}/results/short/{run}")
        P = sorted(W)
        b = sum(W[p]["passed"] and not S[p]["passed"] for p in P)
        c = sum(S[p]["passed"] and not W[p]["passed"] for p in P)
        tasks = sorted({p.split("::")[0] for p in P})
        sums = [sum(int(S[p]["passed"]) - int(W[p]["passed"]) for p in P if p.split("::")[0] == t) for t in tasks]
        pf = sign_flip(sums, rng)
        rows.append(dict(test="short files, pass@1 whole vs search/replace", run=run, answers=len(P), whole_only=b, sr_only=c,
                         mcnemar_p=mcnemar(b, c), task_sign_flip_p=pf))
        print(f"  short {run:28s}: whole only {b:2d}, sr only {c:2d}, McNemar p = {mcnemar(b, c):.2e}, task sign-flip p = {pf:.2e} ({len(tasks)} tasks)")
    return rows


def main():
    rng = np.random.default_rng(0)
    print("=== H-integrity, Qwen2.5-Coder-14B, confirmation set (long files)")
    rows = integrity_rows(rng)
    print("=== Short files")
    rows += short_rows(rng)
    _os.makedirs(ROOT + "/outputs", exist_ok=True)
    pd.DataFrame(rows).to_csv(ROOT + "/outputs/clustered_tests.csv", index=False)


if __name__ == "__main__":
    main()
