"""Confirmatory analysis of a new model, as fixed in docs/chronology.md on 24 November before any of its long-file results.

Confirmation set: the confirmation tasks of the model at the short and 2,000-token levels (short files with the
descriptive instruction; strict criterion on long files, tests on short files). The threshold is the one frozen by
Algorithm 1 on the exploration half (outputs/threshold_<model>.json, written by freeze_threshold.py). Hypotheses,
tested with a task bootstrap of 8,000 resamples, a 5-point margin and Holm's correction within the model:
  H-integrity  on the 2,000-token items, whole-file rewriting leaves the surrounding code intact less often than
               search/replace (exact McNemar test; a search/replace answer that cannot be applied counts as not
               intact; each task has one long-file answer, so the pairs are tasks);
  H-sr-long    search/replace is non-inferior to whole-file rewriting in strict success on the 2,000-token items;
  H-cost       (finite threshold only) the rule is cheaper per solved task than always rewriting at equal prices;
  H-rule       (finite threshold only) the rule is non-inferior to always rewriting in success.
Sensitivity (outside the family): the tolerant and test-only criteria, the other price scenarios, and integrity of
the applied search/replace answers only.

usage: python3 analysis/long/confirmation_new_model.py <model key of planner_common.MODELS>
Output: outputs/confirmation_<model>.csv
"""
import os as _os
import sys, json, re, collections
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from math import comb
import numpy as np, pandas as pd
from planner_common import ROOT, SCENARIOS, MARGIN, load_items, cost
sys.path[:0] = [ROOT + "/src"]
import longfiles as LF

B = 8000


def mcnemar(b, c):
    """Exact two-sided McNemar p-value for ``b`` and ``c`` discordant pairs."""
    n = b + c
    return 1.0 if n == 0 else min(1, 2 * sum(comb(n, k) for k in range(0, min(b, c) + 1)) / 2 ** n)


def norm_lines(code):
    """Non-blank lines of ``code`` with all whitespace removed."""
    return [re.sub(r"\s+", "", l) for l in (code or "").replace("\r\n", "\n").split("\n") if l.strip()]


def lines_lost(r, padding):
    """Number of lines of surrounding code missing from the final program of answer ``r``."""
    out = collections.Counter(norm_lines(r["final_code"]))
    need = collections.Counter(l for piece in padding for l in norm_lines(piece))
    return sum(max(0, k - out[l]) for l, k in need.items())


def outcome(it, r, crit, padding):
    """Success of one answer under a criterion (tests on short files)."""
    if not it["long"]:
        return int(r["passed"])
    if crit == "strict":
        return int(r["passed_strict"])
    if crit == "tests":
        return int(r["passed_tests_only"])
    return int(bool(r["passed_tests_only"]) and r["final_code"] is not None and lines_lost(r, padding) == 0)


def main(model):
    tau_info = json.load(open(f"{ROOT}/outputs/threshold_{model}.json"))
    tau = float("inf") if tau_info["threshold"] == "never" else float(tau_info["threshold"])
    items = load_items(model, "confirmation")
    padding = {p["pid"].split("@")[0]: p["padding"] for p in
               LF.select_shard(LF.load_long(ROOT + "/data/canitedit_long.jsonl", levels=[2000]), "confirmation")}
    for it in items:
        it["pad"] = padding.get(it["task"]) if it["long"] else None
    tasks = sorted({i["task"] for i in items})
    by_task = {t: [i for i in items if i["task"] == t] for t in tasks}
    rng = np.random.default_rng(0)
    boots = [[i for k in rng.choice(len(tasks), len(tasks)) for i in by_task[tasks[k]]] for _ in range(B)]
    use_sr = lambda it, plan: plan == "sr" or (plan == "rule" and it["L"] >= tau)

    for it in items:   # outcomes and costs computed once per item, then summed over resamples
        it["ok"] = {f: {c: outcome(it, it[f], c, it["pad"]) for c in ("strict", "tolerant", "tests")} for f in ("w", "s")}
        it["cost"] = {f: {sc: cost(it[f]["attempts"], it["st"]["sr" if f == "s" else "whole"], **kw) for sc, kw in SCENARIOS.items()}
                      for f in ("w", "s")}
    scen = {tuple(sorted(kw.items())): sc for sc, kw in SCENARIOS.items()}

    def total(its, plan, crit, **kw):
        sc = scen[tuple(sorted(kw.items()))] if kw else "w1"
        c = s = 0
        for it in its:
            f = "s" if use_sr(it, plan) else "w"
            c += it["cost"][f][sc]
            s += it["ok"][f][crit]
        return c, s, len(its)

    def cps(its, plan, crit, **kw):
        c, s, _ = total(its, plan, crit, **kw)
        return c / s if s else float("nan")

    def succ(its, plan, crit):
        return total(its, plan, crit)[1] / len(its)

    long_ = lambda its: [i for i in its if i["long"]]
    rows, fam = [], {}
    print(f"=== {model}: confirmation set of {len(tasks)} tasks, {len(items)} items "
          f"({sum(i['long'] for i in items)} at about 2,000 tokens); frozen threshold {tau_info['threshold']} tokens")
    routed = collections.Counter((i["kind"], use_sr(i, "rule")) for i in items)
    print("  routed to search/replace by the rule: " + ", ".join(f"{k}: {routed[(k, True)]} of {routed[(k, True)] + routed[(k, False)]}" for k in sorted({i['kind'] for i in items})))
    for crit in ("strict", "tolerant", "tests"):
        print(f"\n--- criterion on long files: {crit}")
        sw, sr_, sp = succ(items, "whole", crit), succ(items, "sr", crit), succ(items, "rule", crit)
        lw, ls = succ(long_(items), "whole", crit), succ(long_(items), "sr", crit)
        print(f"  success: rewrite {sw:.3f}, rule {sp:.3f} | long files: rewrite {lw:.3f}, search/replace {ls:.3f}")
        res = {}
        for sc, kw in SCENARIOS.items():
            est = cps(items, "rule", crit, **kw) / cps(items, "whole", crit, **kw)
            v = np.array([cps(b, "rule", crit, **kw) / cps(b, "whole", crit, **kw) for b in boots])
            lo, hi = np.nanpercentile(v, [2.5, 97.5])
            estl = cps(long_(items), "sr", crit, **kw) / cps(long_(items), "whole", crit, **kw)
            print(f"  cost per solved task ({sc}): rule / rewrite x{est:.2f} [{lo:.2f}, {hi:.2f}] | long files, search/replace / rewrite x{estl:.2f}")
            rows.append(dict(model=model, criterion=crit, quantity=f"cost ratio rule/rewrite {sc}", estimate=est, low=lo, high=hi))
            if sc == "w1":
                res["H-cost"] = (est, lo, hi, float(np.mean(v >= 1)))
        d_rule = np.array([succ(b, "rule", crit) - succ(b, "whole", crit) for b in boots])
        d_sr = np.array([succ(long_(b), "sr", crit) - succ(long_(b), "whole", crit) for b in boots])
        res["H-rule"] = (sp - sw, *np.percentile(d_rule, [2.5, 97.5]), float(np.mean(d_rule <= -MARGIN)))
        res["H-sr-long"] = (ls - lw, *np.percentile(d_sr, [2.5, 97.5]), float(np.mean(d_sr <= -MARGIN)))
        print(f"  success difference, rule - rewrite: {(sp - sw) * 100:+.1f} points, one-sided 95% lower bound {np.percentile(d_rule, 5) * 100:+.1f}")
        print(f"  long files, search/replace - rewrite: {(ls - lw) * 100:+.1f} points, one-sided 95% lower bound {np.percentile(d_sr, 5) * 100:+.1f}")
        if crit != "tests":
            L = long_(items)
            intact = lambda it, r: (bool(r["intact"]) if crit == "strict" else (r["final_code"] is not None and lines_lost(r, it["pad"]) == 0))
            wi = [intact(i, i["w"]) for i in L]; si = [intact(i, i["s"]) for i in L]
            b = sum(w and not s for w, s in zip(wi, si)); c = sum(s and not w for w, s in zip(wi, si))
            res["H-integrity"] = (sum(si) - sum(wi), c, b, mcnemar(b, c))
            A = [(w, s) for (w, s), i in zip(zip(wi, si), L) if i["s"]["final_code"] is not None]
            ba = sum(w and not s for w, s in A); ca = sum(s and not w for w, s in A)
            print(f"  surrounding code intact on long files: rewrite {sum(wi)}/{len(L)}, search/replace {sum(si)}/{len(L)} "
                  f"(whole only {b}, search/replace only {c}, McNemar p = {mcnemar(b, c):.4f}) | applied search/replace answers ({len(A)}): "
                  f"whole only {ba}, search/replace only {ca}, p = {mcnemar(ba, ca):.4f}")
        names = ["H-integrity", "H-sr-long"] + (["H-cost", "H-rule"] if tau != float("inf") else [])
        fam_c = sorted(((k, res[k]) for k in names if k in res), key=lambda kv: kv[1][3])
        label = "confirmatory family (Holm)" if crit == "strict" else "same tests, for information"
        print(f"  {label}:")
        stopped = False
        for k, (n_, (est, lo, hi, pv)) in enumerate(fam_c):
            thr = 0.05 / (len(fam_c) - k)
            rejected = (not stopped) and pv <= thr
            stopped = stopped or not rejected
            print(f"    {n_:12s} p = {pv:.4f} ; Holm threshold {thr:.4f} -> H0 {'rejected' if rejected else 'not rejected'}")
            rows.append(dict(model=model, criterion=crit, quantity=n_, estimate=est, low=lo, high=hi, p=pv, holm_threshold=thr, h0_rejected=rejected))
    _os.makedirs(ROOT + "/outputs", exist_ok=True)
    pd.DataFrame(rows).to_csv(f"{ROOT}/outputs/confirmation_{model}.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1])
