"""Real-file check on Aider's refactoring benchmark (28 tasks): pre-specified integrity test and description.

The analysis was fixed in ``docs/chronology.md`` on 25 November, before any run. For each model run (directory
``results/real/<model>-<precision>``): H-real-integrity, whole-file answers keep the untouched lines intact less
often than search/replace answers (exact two-sided McNemar test over the 28 tasks; a search/replace answer that
cannot be applied counts as not intact), with Holm's correction across the models run. The hypothesis is directional:
it is confirmed only when H0 is rejected and search/replace is the format with more intact answers; a rejection in the
other direction is reported as evidence against it. Descriptive results:
the benchmark's check alone and the strict criterion (check and integrity), cost per solved task of search/replace
relative to rewriting under three price scenarios (strict criterion), damage classes (at least 10 lines lost =
massive deletion) and damaged answers that pass the check, the first-attempt errors of search/replace, and the
flags of the integrity guard G1 on the whole-file answers.

usage: python3 analysis/real/real_files.py
Output: outputs/real_files.csv
"""
import os as _os
ROOT = _os.environ.get("EDITPLAN_ROOT") or _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys, glob, collections
sys.path[:0] = [ROOT + "/src", ROOT + "/analysis/long"]
from math import comb
import numpy as np, pandas as pd
import editfmt as E, refactorfiles as RF
from integrity_guard import guard_signals, guard_flags

ORDER = ["seed-coder-8b-16bit", "qwen2.5-coder-14b-4bit", "mellum2-12b-a2.5b-16bit", "granite-4.1-8b-16bit"]
SC = {"w1": dict(w=1), "w5": dict(w=5), "w5 cache": dict(w=5, cache=0.1)}


def mcnemar(b, c):
    """Exact two-sided McNemar p-value."""
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(0, min(b, c) + 1)) / 2 ** n)


def cost(atts, s, w=1, cache=None):
    """Input + w * output tokens; with ``cache``, the static prefix of the first attempt at that fraction of its price."""
    return sum((a["input_tokens"] - (1 - cache) * s if (cache is not None and i == 0) else a["input_tokens"]) + w * a["output_tokens"]
               for i, a in enumerate(atts))


def holm(pvals):
    """Holm step-down decisions at level 0.05 for a dictionary name -> p-value."""
    out, stop = {}, False
    for i, (k, p) in enumerate(sorted(pvals.items(), key=lambda kv: kv[1])):
        thr = 0.05 / (len(pvals) - i)
        rej = (not stop) and p <= thr
        stop = stop or not rej
        out[k] = (thr, rej)
    return out


def main():
    problems = {p["pid"]: p for p in RF.load_refactor(ROOT + "/data/aider_refactor.jsonl")}
    runs = [m for m in ORDER if glob.glob(f"{ROOT}/results/real/{m}/real_{m}_whole.jsonl")]
    rows, pvals, direction = [], {}, {}
    for m in runs:
        d = f"{ROOT}/results/real/{m}"
        W = {r["pid"]: r for r in E.load_jsonl(f"{d}/real_{m}_whole.jsonl")}
        S = {r["pid"]: r for r in E.load_jsonl(f"{d}/real_{m}_sr.jsonl")}
        F = pd.read_csv(f"{d}/features_real.csv").set_index("pid")
        P = sorted(W)
        assert set(P) == set(S) == set(problems)
        st = {f: float(np.median([X[p]["attempts"][0]["input_tokens"] - F.loc[p, "before_tokens"] - F.loc[p, "instr_tokens"] for p in P]))
              for f, X in (("whole", W), ("sr", S))}
        b = sum(W[p]["intact"] and not S[p]["intact"] for p in P)
        c = sum(S[p]["intact"] and not W[p]["intact"] for p in P)
        pvals[m] = mcnemar(b, c)
        direction[m] = "search/replace" if c > b else ("rewrite" if b > c else "none")
        print(f"=== {m}: {len(P)} tasks, file {F.before_tokens.median():.0f} tokens (median), {F.before_tokens.min():.0f} to {F.before_tokens.max():.0f}")
        for nm, X in (("whole", W), ("sr", S)):
            dmg = [p for p in P if X[p]["final_code"] is not None and not X[p]["intact"]]
            dele = [p for p in dmg if (X[p]["lost_lines"] or 0) >= RF.DELETION_LINES]
            print(f"  {nm:5s} applied {np.mean([X[p]['applied'] for p in P]):.2f} | check only {np.mean([X[p]['passed_tests_only'] for p in P]):.2f}"
                  f" | strict {np.mean([X[p]['passed_strict'] for p in P]):.2f} | intact {sum(X[p]['intact'] for p in P)}/{len(P)}"
                  f" | damaged {len(dmg)} (massive deletions {len(dele)}; passing the check {sum(X[p]['passed_tests_only'] for p in dmg)})"
                  f" | output {np.mean([X[p]['output_tokens'] for p in P]):.0f} tokens")
            rows.append(dict(model=m, fmt=nm, applied=np.mean([X[p]["applied"] for p in P]),
                             check_only=np.mean([X[p]["passed_tests_only"] for p in P]), strict=np.mean([X[p]["passed_strict"] for p in P]),
                             intact=sum(X[p]["intact"] for p in P), damaged=len(dmg), deletions=len(dele),
                             damaged_passing_check=sum(X[p]["passed_tests_only"] for p in dmg)))
        for sc, kw in SC.items():
            sw = sum(W[p]["passed_strict"] for p in P); ss = sum(S[p]["passed_strict"] for p in P)
            if sw and ss:
                r = (sum(cost(S[p]["attempts"], st["sr"], **kw) for p in P) / ss) / (sum(cost(W[p]["attempts"], st["whole"], **kw) for p in P) / sw)
                print(f"  cost per solved task, search/replace / rewrite ({sc}): x{r:.2f}")
                rows.append(dict(model=m, measure=f"cost ratio {sc}", value=r))
            else:
                print(f"  cost per solved task, search/replace / rewrite ({sc}): not defined (no strict success in one format)")
        print(f"  first-attempt errors of search/replace: {dict(collections.Counter(S[p]['first_error'] for p in P if S[p]['first_error']))}")
        g1 = [(guard_flags(guard_signals(problems[p]["before"], problems[p]["instruction"], W[p]["final_code"]))["G1"], W[p]) for p in P if W[p]["final_code"] is not None]
        dele_w = [f for f, r in g1 if not r["intact"] and (r["lost_lines"] or 0) >= RF.DELETION_LINES]
        intact_w = [f for f, r in g1 if r["intact"]]
        print(f"  guard G1 on whole-file answers: massive deletions flagged {sum(dele_w)}/{len(dele_w)}, intact answers flagged {sum(intact_w)}/{len(intact_w)}")
        print(f"  H-real-integrity: whole only intact {b}, search/replace only {c}, McNemar p = {pvals[m]:.4f}")
        rows.append(dict(model=m, measure="H-real-integrity", whole_only=b, sr_only=c, p=pvals[m]))
    if pvals:
        print(f"\n=== H-real-integrity with Holm's correction across the {len(pvals)} model(s) run")
        for m, (thr, rej) in holm(pvals).items():
            if not rej:
                verdict = "H0 not rejected -> not confirmed"
            elif direction[m] == "search/replace":
                verdict = "H0 rejected, search/replace keeps more files intact -> confirmed"
            else:
                verdict = "H0 rejected in the opposite direction (rewriting keeps more files intact) -> not confirmed"
            print(f"  {m:28s} p = {pvals[m]:.4f} ; Holm threshold {thr:.4f} -> {verdict}")
            rows.append(dict(model=m, measure="Holm", p=pvals[m], threshold=thr, rejected=rej, more_intact=direction[m],
                             confirmed=bool(rej and direction[m] == "search/replace")))
    _os.makedirs(ROOT + "/outputs", exist_ok=True)
    pd.DataFrame(rows).to_csv(ROOT + "/outputs/real_files.csv", index=False)


if __name__ == "__main__":
    main()
