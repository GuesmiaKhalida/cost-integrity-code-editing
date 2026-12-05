"""Sample of answers that pass the tests but fail the strict criterion, for two independent human raters.

Population: every applied answer on padded files (1,000 and 2,000 tokens, both halves, all models) whose tests
pass but whose surrounding code is not kept intact. The sample is stratified by edit format (half whole-file,
half search/replace when enough answers exist) and drawn with a fixed seed. For each answer the sheet shows the
instruction and a unified diff between the original file and the final file, limited to the changed lines.

Raters label each answer independently, without seeing the other rater's labels:
  R  real damage: a change a reviewer would reject (code removed, behaviour or meaning of other code changed);
  H  harmless: same behaviour and meaning (formatting, comments, order of independent definitions, renamed local);
  U  unsure.
Agreement is reported with Cohen's kappa by rating_agreement() once both label columns are filled.

usage: python3 analysis/long/rating_sheet.py [n_per_format]
Output: outputs/rating_sheet.md (to read) and outputs/rating_sheet.csv (to fill: columns rater_1, rater_2).
"""
import difflib
import glob
import json
import os
import random
import re
import sys

import pandas as pd

ROOT = os.environ.get("EDITPLAN_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = [ROOT + "/data/canitedit_long.jsonl"]
SEED = 20261130
MAX_DIFF_LINES = 60


def load_problems():
    """Padded problems keyed by full_name (task@level)."""
    out = {}
    for path in DATA:
        for line in open(path):
            r = json.loads(line)
            out[r["full_name"]] = r
    return out


def population():
    """Applied answers on padded files that pass the tests and fail the integrity check."""
    rows = []
    for path in sorted(glob.glob(ROOT + "/results/long/*_L[12]000_*/long_*_{whole,sr}.jsonl".replace("{whole,sr}", "*"))):
        run = os.path.basename(os.path.dirname(path))
        if not (path.endswith("_whole.jsonl") or path.endswith("_sr.jsonl")):
            continue
        if not re.search(r"_L\d+_(exploration|confirmation)$", run):
            continue   # repeated runs and prompt variants (suffix after the half) are analysed in sensitivity_runs.py
        for line in open(path):
            r = json.loads(line)
            if r.get("final_code") is None or not r.get("passed_tests_only") or r.get("intact"):
                continue
            rows.append(dict(run=run, model=run.split("_L")[0], fmt=r["fmt"], pid=r["pid"], final_code=r["final_code"]))
    return rows


def lines_lost(problem, code):
    """Lines of surrounding code (whitespace ignored) that no longer appear in the answer."""
    import collections
    nw = lambda c: [re.sub(r"\s+", "", l) for l in (c or "").split("\n") if l.strip()]
    out = collections.Counter(nw(code))
    need = collections.Counter(l for pc in problem["padding"] for l in nw(pc))
    return sum(max(0, k - out[l]) for l, k in need.items())


def diff(before, after):
    """Unified diff of the changed lines, truncated to MAX_DIFF_LINES."""
    d = list(difflib.unified_diff(before.splitlines(), after.splitlines(), "original", "answer", n=1, lineterm=""))
    if len(d) > MAX_DIFF_LINES:
        d = d[:MAX_DIFF_LINES] + [f"... ({len(d) - MAX_DIFF_LINES} more diff lines)"]
    return "\n".join(d)


def main(n_per_format=30):
    P = load_problems()
    pop = population()
    rng = random.Random(SEED)
    sample = []
    for fmt in ("whole", "sr"):
        group = [r for r in pop if r["fmt"] == fmt]
        sample += rng.sample(group, min(n_per_format, len(group)))
    rng.shuffle(sample)
    for r in pop:
        n = lines_lost(P[r["pid"].split("::")[0]], r["final_code"])
        r["class"] = "deletion (10+ lines)" if n >= 10 else ("changed neighbouring code (1-9 lines)" if n else "form or order only")
    print(pd.DataFrame(pop).groupby(["fmt", "class"]).size().to_string())
    print(f"population: {len(pop)} answers (whole {sum(r['fmt'] == 'whole' for r in pop)}, sr {sum(r['fmt'] == 'sr' for r in pop)}); sample {len(sample)}")
    md = ["# Rating sheet: answers that pass the tests but change the surrounding code", "",
          "Label each item R (real damage), H (harmless) or U (unsure) in outputs/rating_sheet.csv, column rater_1 or rater_2.",
          "Rate independently. The edit format is hidden on purpose.", ""]
    rows = []
    for i, r in enumerate(sample, 1):
        p = P[r["pid"].split("::")[0]]
        style = r["pid"].split("::")[1]
        md += [f"## Item {i:02d} ({r['pid'].split('::')[0]})", "", "Instruction: " + p["instruction_" + style], "",
               "```diff", diff(p["before"], r["final_code"]), "```", ""]
        rows.append(dict(item=i, pid=r["pid"], run=r["run"], fmt=r["fmt"], lost_class=r["class"], rater_1="", rater_2=""))
    os.makedirs(ROOT + "/outputs", exist_ok=True)
    open(ROOT + "/outputs/rating_sheet.md", "w").write("\n".join(md))
    pd.DataFrame(rows).to_csv(ROOT + "/outputs/rating_sheet.csv", index=False)


def rating_agreement(path=ROOT + "/outputs/rating_sheet.csv"):
    """Share of real damage per format and Cohen's kappa between the two raters (once both columns are filled)."""
    from sklearn.metrics import cohen_kappa_score
    D = pd.read_csv(path).dropna(subset=["rater_1", "rater_2"])
    print(f"Cohen's kappa: {cohen_kappa_score(D.rater_1, D.rater_2):.2f} on {len(D)} items")
    for fmt, g in D.groupby("fmt"):
        both = ((g.rater_1 == "R") & (g.rater_2 == "R")).mean()
        print(f"  {fmt:6s} real damage for both raters: {both:.2f} ({len(g)} items)")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 30)
