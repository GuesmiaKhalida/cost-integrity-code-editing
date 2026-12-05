"""14B (4-bit), confirmation set: the four confirmatory hypotheses under each success criterion (sensitivity).

The confirmatory family (``extended_confirmation_14b.py``) judges long files by the strict criterion. This script
repeats the same tests on the same 150 items with the same bootstrap resamples under three criteria for long
files, short files being always judged by their tests:
  strict     tests pass and every piece of surrounding code appears unchanged and contiguous (reproduces Table 7);
  tolerant   tests pass and no line of surrounding code disappears; whitespace inside lines and order are free;
  tests      tests pass, whatever happens to the surrounding code.
For H-integrity, the surrounding code counts as intact under the strict criterion as logged (``intact``) and under
the tolerant criterion when the answer was applied and no line of surrounding code was lost; the hypothesis is not
defined for the test-only criterion. Holm's correction is applied within each criterion, over the hypotheses
defined for it. These tests are a sensitivity analysis, not part of the confirmatory family.

Output: outputs/tolerant_sensitivity.csv
"""
import os as _os
ROOT = _os.environ.get("EDITPLAN_ROOT") or _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys, re, collections
sys.path[:0] = [ROOT + "/src", ROOT + "/analysis/offline"]
import numpy as np, pandas as pd, editfmt as E, longfiles as LF
from common import load as load_short
from math import comb

TAU, MARGIN, B = 1000, 0.05, 8000
CRITERIA = ("strict", "tolerant", "tests")
SCENARIOS = {"w1": dict(w=1), "w5": dict(w=5), "w5 cache": dict(w=5, cache=0.1)}


def cost(atts, s, w=1, cache=None):
    """Cost of a list of attempts: input + w * output; with ``cache``, the static prefix ``s`` of the first
    attempt is charged at the fraction ``cache`` of its price."""
    return sum((a["input_tokens"] - (1 - cache) * s if (cache is not None and i == 0) else a["input_tokens"]) + w * a["output_tokens"]
               for i, a in enumerate(atts))


def mcnemar(b, c):
    """Exact two-sided McNemar p-value for ``b`` and ``c`` discordant pairs."""
    n = b + c
    return 1.0 if n == 0 else min(1, 2 * sum(comb(n, k) for k in range(0, min(b, c) + 1)) / 2 ** n)


def prefix(X, F):
    """Median number of input tokens of the static prompt prefix (instructions and example) of a run."""
    return float(np.median([X[p]["attempts"][0]["input_tokens"] - F.loc[p, "before_tokens"] - F.loc[p, "instr_tokens"] for p in X]))


def norm_lines(code):
    """Non-blank lines of ``code`` with all whitespace removed."""
    return [re.sub(r"\s+", "", l) for l in (code or "").replace("\r\n", "\n").split("\n") if l.strip()]


def lines_lost(r, padding):
    """Number of lines of surrounding code missing from the final program of answer ``r``."""
    out = collections.Counter(norm_lines(r["final_code"]))
    need = collections.Counter(l for piece in padding for l in norm_lines(piece))
    return sum(max(0, k - out[l]) for l, k in need.items())


def long_outcomes(r, padding):
    """Success under each criterion and intactness (strict, tolerant) of one long-file answer."""
    applied = r["final_code"] is not None
    tol_intact = applied and lines_lost(r, padding) == 0
    return {"ok": {"strict": int(r["passed_strict"]), "tolerant": int(bool(r["passed_tests_only"]) and tol_intact),
                   "tests": int(r["passed_tests_only"])},
            "intact": {"strict": int(r["intact"]), "tolerant": int(tol_intact)}}


def load_items():
    """The 150 items of the confirmatory set: 50 confirmation tasks at 1,000 and 2,000 tokens and their short files."""
    W1, S1, F1 = load_short("14B")
    st1 = {"whole": prefix(W1, F1), "sr": prefix(S1, F1)}
    items = []
    for level in (1000, 2000):
        d = ROOT + f"/results/long/qwen2.5-coder-14b-4bit_L{level}_confirmation"
        tag = f"long_qwen2.5-coder-14b-4bit_L{level}_confirmation"
        W = {r["pid"]: r for r in E.load_jsonl(f"{d}/{tag}_whole.jsonl")}
        S = {r["pid"]: r for r in E.load_jsonl(f"{d}/{tag}_sr.jsonl")}
        F = pd.read_csv(f"{d}/features_long.csv").set_index("pid")
        PR = {p["pid"]: p for p in LF.select_shard(LF.load_long(ROOT + "/data/canitedit_long.jsonl", levels=[level]), "confirmation")}
        st = {"whole": prefix(W, F), "sr": prefix(S, F)}
        for p in sorted(W):
            ow, os_ = long_outcomes(W[p], PR[p]["padding"]), long_outcomes(S[p], PR[p]["padding"])
            items.append({"task": p.split("@")[0], "kind": f"L{level}", "L": F.loc[p, "before_tokens"],
                          "whole": (W[p]["attempts"], st["whole"], ow["ok"]), "sr": (S[p]["attempts"], st["sr"], os_["ok"]),
                          "w_intact": ow["intact"], "s_intact": os_["intact"]})
    tasks = sorted({i["task"] for i in items})
    for t in tasks:
        p = t + "::descriptive"
        items.append({"task": t, "kind": "short", "L": F1.loc[p, "before_tokens"],
                      "whole": (W1[p]["attempts"], st1["whole"], {c: int(W1[p]["passed"]) for c in CRITERIA}),
                      "sr": (S1[p]["attempts"], st1["sr"], {c: int(S1[p]["passed"]) for c in CRITERIA})})
    return items, tasks


CHOOSE = {"whole": lambda it: "whole", "sr": lambda it: "sr", "rule": lambda it: "sr" if it["L"] >= TAU else "whole"}


def outcome(its, plan, crit, **kw):
    """(total cost, number solved, number of items) of a plan under a criterion."""
    r = [(cost(it[CHOOSE[plan](it)][0], it[CHOOSE[plan](it)][1], **kw), it[CHOOSE[plan](it)][2][crit]) for it in its]
    return sum(c for c, _ in r), sum(o for _, o in r), len(r)


def cost_per_solved(its, plan, crit, **kw):
    """Cost per solved item of a plan."""
    c, s, _ = outcome(its, plan, crit, **kw)
    return c / max(1, s)


def success(its, plan, crit):
    """Share of items solved by a plan."""
    _, s, n = outcome(its, plan, crit)
    return s / n


def long_only(its):
    """Long-file items of a list."""
    return [i for i in its if i["kind"] != "short"]


def main():
    items, tasks = load_items()
    by_task = {t: [i for i in items if i["task"] == t] for t in tasks}
    rng = np.random.default_rng(0)
    boots = [[i for k in rng.choice(len(tasks), len(tasks)) for i in by_task[tasks[k]]] for _ in range(B)]
    rows = []
    print(f"=== Confirmation set: {len(tasks)} tasks, {len(items)} items, threshold {TAU} tokens, {B} task resamples")
    for crit in CRITERIA:
        print(f"\n--- criterion on long files: {crit}")
        fam = {}
        sw, sr_, sp = success(items, "whole", crit), success(items, "sr", crit), success(items, "rule", crit)
        print(f"  success: always rewrite {sw:.3f}, rule {sp:.3f} ; long files: rewrite {success(long_only(items), 'whole', crit):.3f}, "
              f"search/replace {success(long_only(items), 'sr', crit):.3f}")
        for sc, kw in SCENARIOS.items():
            v = np.array([cost_per_solved(b, "rule", crit, **kw) / cost_per_solved(b, "whole", crit, **kw) for b in boots])
            est = cost_per_solved(items, "rule", crit, **kw) / cost_per_solved(items, "whole", crit, **kw)
            lo, hi = np.percentile(v, [2.5, 97.5])
            print(f"  cost per solved task, rule / rewrite ({sc}): x{est:.2f} [{lo:.2f}, {hi:.2f}]")
            rows.append(dict(criterion=crit, quantity=f"cost ratio rule/rewrite {sc}", estimate=est, low=lo, high=hi, p=np.nan))
            if sc == "w1":
                fam["H-cost"] = (est, lo, hi, float(np.mean(v >= 1)))
        d_rule = np.array([success(b, "rule", crit) - success(b, "whole", crit) for b in boots])
        d_sr = np.array([success(long_only(b), "sr", crit) - success(long_only(b), "whole", crit) for b in boots])
        fam["H-rule"] = (sp - sw, *np.percentile(d_rule, [2.5, 97.5]), float(np.mean(d_rule <= -MARGIN)))
        est_sr = success(long_only(items), "sr", crit) - success(long_only(items), "whole", crit)
        fam["H-sr-long"] = (est_sr, *np.percentile(d_sr, [2.5, 97.5]), float(np.mean(d_sr <= -MARGIN)))
        print(f"  success difference rule - rewrite: {(sp - sw) * 100:+.1f} points, one-sided 95% lower bound {np.percentile(d_rule, 5) * 100:+.1f}")
        print(f"  long files, search/replace - rewrite: {est_sr * 100:+.1f} points, one-sided 95% lower bound {np.percentile(d_sr, 5) * 100:+.1f}")
        if crit != "tests":
            L = long_only(items)
            wi = sum(i["w_intact"][crit] for i in L); si = sum(i["s_intact"][crit] for i in L)
            b = sum(i["w_intact"][crit] and not i["s_intact"][crit] for i in L)
            c = sum(i["s_intact"][crit] and not i["w_intact"][crit] for i in L)
            print(f"  long files, surrounding code intact: rewrite {wi}/{len(L)}, search/replace {si}/{len(L)} ; discordant {c} / {b}")
            fam["H-integrity"] = (si - wi, c, b, mcnemar(b, c))
        print("  Holm within this criterion:")
        ranked = sorted(fam.items(), key=lambda kv: kv[1][3])
        for k, (name, (est, lo, hi, pv)) in enumerate(ranked):
            thr = 0.05 / (len(ranked) - k)
            verdict = "rejected" if pv <= thr else "not rejected"
            print(f"    {name:12s} p = {pv:.4f} ; threshold {thr:.4f} -> H0 {verdict}")
            rows.append(dict(criterion=crit, quantity=name, estimate=est, low=lo, high=hi, p=pv, holm_threshold=thr, h0_rejected=pv <= thr))
    _os.makedirs(ROOT + "/outputs", exist_ok=True)
    pd.DataFrame(rows).to_csv(ROOT + "/outputs/tolerant_sensitivity.csv", index=False)


if __name__ == "__main__":
    main()
