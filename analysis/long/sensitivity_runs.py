"""Two sensitivity runs requested in review, analysed as fixed on 1 December 2026 before either run (descriptive).

A. Repeated run of Qwen2.5-Coder-14B (4-bit), 2,000 tokens, confirmation half, batch size 4 instead of 8, compared
   with the logged run on the same 50 problems: share of first attempts whose generated text is identical, and for
   each format the strict success, the test-only success, the number of intact answers and the number of applied
   search/replace answers; the integrity comparison between the formats (discordant pairs, exact McNemar test) and
   the cost per solved task of search/replace relative to rewriting (strict criterion, w = 1 and w = 5) in both runs.
   Reading fixed in advance: the conclusions at this level are called reproduced if, in the repeated run, the
   direction of each comparison between the formats (strict success, intact answers, cost per solved task) is the
   same as in the logged run.

B. DeepSeek-Coder-6.7B, 2,000 tokens, confirmation half, adapted prompt (src/adaptedprompt.py, variant adapted-a1)
   compared with the frozen prompt on the same 50 problems: for each format the first-attempt application rate, the
   number of whole-file answers that lose at least 10 lines of surrounding code, the strict and test-only success,
   the intact answers and the cost per solved task; the integrity comparison between the formats under each prompt.
   Exploratory: no hypothesis is tested, and the frozen-prompt results of the paper are not replaced.

usage: python3 analysis/long/sensitivity_runs.py [rerun_dir_A] [rerun_dir_B]
Output: outputs/sensitivity_runs.csv (only for the runs whose results are present).
"""
import json
import os
import sys

import pandas as pd
from scipy.stats import binomtest

ROOT = os.environ.get("EDITPLAN_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = ROOT + "/results/long/"
RUNS = {
    "A": ("qwen2.5-coder-14b-4bit_L2000_confirmation", "qwen2.5-coder-14b-4bit_L2000_confirmation_batch4",
          "logged run (batch 8)", "repeated run (batch 4)"),
    "B": ("deepseek-coder-6.7b-16bit_L2000_confirmation", "deepseek-coder-6.7b-16bit_L2000_confirmation_adapted-a1",
          "frozen prompt", "adapted prompt"),
}
DELETION_LINES = 10


def load(run_dir):
    """Rows of both formats of a run directory, keyed by (format, problem)."""
    name = os.path.basename(run_dir.rstrip("/"))
    rows = {}
    for fmt in ("whole", "sr"):
        with open(f"{run_dir}/long_{name}_{fmt}.jsonl") as f:
            for line in f:
                r = json.loads(line)
                rows[(fmt, r["pid"])] = r
    return rows


def lost_lines(row, problem):
    """Lines of surrounding code (whitespace ignored) missing from the final program, or None without one."""
    import collections
    import re
    if row.get("final_code") is None:
        return None
    nw = lambda c: [re.sub(r"\s+", "", l) for l in c.split("\n") if l.strip()]
    out = collections.Counter(nw(row["final_code"]))
    need = collections.Counter(l for pc in problem["padding"] for l in nw(pc))
    return sum(max(0, k - out[l]) for l, k in need.items())


def cost_ratio(rows, pids, w):
    """Cost per solved task (strict) of search/replace divided by that of rewriting; None if a format solves none."""
    def cps(fmt):
        tok = sum(rows[(fmt, p)]["input_tokens"] + w * rows[(fmt, p)]["output_tokens"] for p in pids)
        solved = sum(rows[(fmt, p)]["passed_strict"] for p in pids)
        return tok / solved if solved else None
    a, b = cps("sr"), cps("whole")
    return round(a / b, 3) if a and b else None


def mcnemar(x, y):
    """Exact two-sided McNemar test on paired booleans; returns (x only, y only, p)."""
    b = sum(i and not j for i, j in zip(x, y))
    c = sum(j and not i for i, j in zip(x, y))
    return b, c, (binomtest(b, b + c).pvalue if b + c else 1.0)


def summary(rows, pids, problems):
    """Per-format quantities of one run."""
    out = {}
    for fmt in ("whole", "sr"):
        R = [rows[(fmt, p)] for p in pids]
        out[f"{fmt}_strict"] = sum(r["passed_strict"] for r in R)
        out[f"{fmt}_tests"] = sum(r["passed_tests_only"] for r in R)
        out[f"{fmt}_intact"] = sum(bool(r["intact"]) for r in R)
        out[f"{fmt}_applied_first"] = sum(bool(r["applied_first"]) for r in R)
        out[f"{fmt}_deletions"] = sum((lost_lines(r, problems[p.split("::")[0]]) or 0) >= DELETION_LINES for r, p in zip(R, pids))
    wi = [bool(rows[("whole", p)]["intact"]) for p in pids]
    si = [bool(rows[("sr", p)]["intact"]) for p in pids]
    b, c, pv = mcnemar(si, wi)
    out.update(integrity_sr_only=b, integrity_whole_only=c, integrity_p=round(pv, 4),
               cost_ratio_w1=cost_ratio(rows, pids, 1), cost_ratio_w5=cost_ratio(rows, pids, 5))
    return out


def compare(key, rerun_dir=None):
    """Print and return the comparison of one sensitivity run with its reference run."""
    ref_name, new_name, ref_label, new_label = RUNS[key]
    new_dir = rerun_dir or RES + new_name
    if not os.path.exists(new_dir):
        print(f"{key}. {new_label}: not run yet ({new_dir})")
        return []
    problems = {}
    with open(ROOT + "/data/canitedit_long.jsonl") as f:
        for line in f:
            r = json.loads(line)
            problems[r["full_name"]] = r
    ref, new = load(RES + ref_name), load(new_dir)
    pids = sorted({p for _, p in ref} & {p for _, p in new})
    print(f"\n=== {key}. {ref_label} versus {new_label}: {len(pids)} problems in both runs")
    same = {fmt: sum(ref[(fmt, p)]["attempts"][0].get("raw") == new[(fmt, p)]["attempts"][0].get("raw") for p in pids)
            for fmt in ("whole", "sr")}
    print("  identical first-attempt generations:", {f: f"{n}/{len(pids)}" for f, n in same.items()})
    A, B = summary(ref, pids, problems), summary(new, pids, problems)
    rows = []
    for k in A:
        print(f"  {k:24s} {str(A[k]):>8s} -> {str(B[k]):>8s}")
        rows.append(dict(run=key, quantity=k, reference=A[k], sensitivity=B[k]))
    for fmt in ("whole", "sr"):
        b, c, pv = mcnemar([ref[(fmt, p)]["passed_strict"] for p in pids], [new[(fmt, p)]["passed_strict"] for p in pids])
        print(f"  strict success of {fmt}, reference only {b}, sensitivity only {c}, exact McNemar p = {pv:.3f}")
        rows.append(dict(run=key, quantity=f"{fmt}_strict_discordant", reference=b, sensitivity=c))
        rows.append(dict(run=key, quantity=f"identical_first_{fmt}", reference=len(pids), sensitivity=same[fmt]))
    if key == "A":
        sign = lambda x: (x > 0) - (x < 0)
        dirs = [(A["sr_strict"] - A["whole_strict"], B["sr_strict"] - B["whole_strict"]),
                (A["sr_intact"] - A["whole_intact"], B["sr_intact"] - B["whole_intact"]),
                ((A["cost_ratio_w1"] or 1) - 1, (B["cost_ratio_w1"] or 1) - 1)]
        verdict = all(sign(x) == sign(y) for x, y in dirs)
        print("  reading fixed in advance: directions of the format comparisons",
              "the same in both runs (reproduced)" if verdict else "NOT all the same (not reproduced)")
        rows.append(dict(run=key, quantity="directions_reproduced", reference="", sensitivity=verdict))
    return rows


def main():
    args = sys.argv[1:] + [None, None]
    out = compare("A", args[0]) + compare("B", args[1])
    if out:
        pd.DataFrame(out).to_csv(ROOT + "/outputs/sensitivity_runs.csv", index=False)


if __name__ == "__main__":
    main()
