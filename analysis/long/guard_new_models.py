"""Pre-specified evaluation of the integrity guard on the three model families added after it was frozen.

The guard rules (G1, G3) are defined in ``integrity_guard.py``. The criteria were recorded in
``docs/chronology.md`` on 18 November, before any run of the new families: on the whole-file answers of Granite-8B,
Seed-Coder-8B and Mellum2-12B at the 2,000-token level, both halves pooled, G1 must flag at least 90% of the answers
that lose at least 10 lines of surrounding code, with a lower 95% Clopper-Pearson bound of at least 75% (tested
only if there are at least 10 such answers), and at most 10% of the intact answers, with an upper 95% bound of at
most 15%. Both two-sided and one-sided 95% bounds are reported.

Descriptive results: rule G3, damaged answers that pass the tests, false alarms on applied search/replace answers,
and the guarded pipeline (a whole-file answer flagged by G1, or not applicable, is replaced by the search/replace
answer, whose cost is added) compared with always rewriting and with always using search/replace, which is what the
frozen length threshold of each of these models does at the 2,000-token level.

usage: python3 analysis/long/guard_new_models.py
Output: outputs/guard_new_models.csv
"""
import os as _os
import sys, json, collections
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import pandas as pd
from scipy.stats import beta
from planner_common import ROOT, SCENARIOS, load_items, cost
from integrity_guard import guard_signals, guard_flags, _norm_lines, DELETION_LINES

NEW_MODELS = ["Granite-8B", "Seed-Coder-8B", "Mellum2-12B"]


def clopper_pearson(k, n, level=0.95, sided=2):
    """Lower and upper Clopper-Pearson bounds of a binomial proportion (two-sided or one-sided)."""
    a = (1 - level) / sided
    lo = 0.0 if k == 0 else beta.ppf(a, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - a, k + 1, n - k)
    return lo, hi


def lost_lines(final_code, padding):
    """Lines of surrounding code missing from an answer."""
    kept = collections.Counter(_norm_lines(final_code))
    return sum(sum(max(0, k - kept[l]) for l, k in collections.Counter(_norm_lines(p)).items()) for p in padding)


def main():
    raw = {}
    for line in open(ROOT + "/data/canitedit_long.jsonl"):
        r = json.loads(line)
        raw[r["full_name"]] = r
    rows = []
    for model in NEW_MODELS:
        for half in ("exploration", "confirmation"):
            for it in load_items(model, half, levels=(2000,)):
                if it["kind"] != "L2000":
                    continue
                pr = raw[it["w"]["pid"].split("::")[0]]
                rec = dict(model=model, half=half, task=it["task"], item=it)
                for fmt, r in (("whole", it["w"]), ("sr", it["s"])):
                    applied = r["final_code"] is not None
                    flags = guard_flags(guard_signals(pr["before"], pr["instruction_descriptive"], r["final_code"])) if applied else {"G1": True, "G3": True}
                    rec.update({f"{fmt}_applied": applied, f"{fmt}_intact": bool(r["intact"]) if applied else None,
                                f"{fmt}_deletion": applied and lost_lines(r["final_code"], pr["padding"]) >= DELETION_LINES,
                                f"{fmt}_tests": bool(r["passed_tests_only"]), f"{fmt}_G1": flags["G1"], f"{fmt}_G3": flags["G3"]})
                rows.append(rec)
    D = pd.DataFrame(rows)
    out = []
    W = D[D.whole_applied]
    dele, intact = W[W.whole_deletion], W[W.whole_intact == True]
    k1, n1 = int(dele.whole_G1.sum()), len(dele)
    k2, n2 = int(intact.whole_G1.sum()), len(intact)
    lo2, hi2 = clopper_pearson(k1, n1); lo1, _ = clopper_pearson(k1, n1, sided=1)
    flo2, fhi2 = clopper_pearson(k2, n2); _, fhi1 = clopper_pearson(k2, n2, sided=1)
    print("=== Pre-specified criteria (whole-file answers, 2,000 tokens, Granite-8B + Seed-Coder-8B + Mellum2-12B, both halves)")
    print(f"  massive deletions flagged by G1: {k1}/{n1} = {k1 / n1:.1%}; lower bound {lo2:.1%} (two-sided 95%), {lo1:.1%} (one-sided 95%)"
          f" -> {'met' if n1 >= 10 and k1 / n1 >= 0.90 and lo2 >= 0.75 else 'not met'} (criterion: >= 90%, bound >= 75%)")
    print(f"  intact answers flagged by G1 (false alarms): {k2}/{n2} = {k2 / n2:.1%}; upper bound {fhi2:.1%} (two-sided 95%), {fhi1:.1%} (one-sided 95%)"
          f" -> {'met' if k2 / n2 <= 0.10 and fhi2 <= 0.15 else 'not met'} (criterion: <= 10%, bound <= 15%)")
    out += [dict(part="criterion", measure="deletions flagged by G1", k=k1, n=n1, share=k1 / n1, bound_two_sided=lo2, bound_one_sided=lo1),
            dict(part="criterion", measure="false alarms of G1 on intact answers", k=k2, n=n2, share=k2 / n2, bound_two_sided=fhi2, bound_one_sided=fhi1)]
    print("\n=== Descriptive")
    dam = W[W.whole_intact == False]
    other = dam[~dam.whole_deletion]
    for rule in ("G1", "G3"):
        parts = {"all damaged": dam, "massive deletions": dele, "other damage": other, "damaged passing the tests": dam[dam.whole_tests],
                 "false alarms on intact": intact}
        print(f"  whole, {rule}: " + " ; ".join(f"{k} {int(v[f'whole_{rule}'].sum())}/{len(v)}" for k, v in parts.items()))
        for k, v in parts.items():
            out.append(dict(part="descriptive", measure=f"whole, {rule}, {k}", k=int(v[f"whole_{rule}"].sum()), n=len(v)))
    S = D[D.sr_applied]
    for rule in ("G1", "G3"):
        si = S[S.sr_intact == True]
        print(f"  applied search/replace, {rule}: false alarms on intact {int(si[f'sr_{rule}'].sum())}/{len(si)}")
        out.append(dict(part="descriptive", measure=f"search/replace, {rule}, false alarms on intact", k=int(si[f"sr_{rule}"].sum()), n=len(si)))
    for model in NEW_MODELS:
        g = W[W.model == model]
        print(f"  {model:14s} deletions flagged {int(g[g.whole_deletion].whole_G1.sum())}/{int(g.whole_deletion.sum())} ; "
              f"false alarms {int(g[g.whole_intact == True].whole_G1.sum())}/{int((g.whole_intact == True).sum())}")
    print("\n=== Guarded pipeline at 2,000 tokens (strict success; cost per solved task relative to always rewriting)")
    for model in NEW_MODELS + ["all three"]:
        g = D if model == "all three" else D[D.model == model]
        res = {}
        for name in ("rewrite", "search/replace", "guarded"):
            for sc, kw in SCENARIOS.items():
                c = s = intact_n = 0
                for _, r in g.iterrows():
                    it = r["item"]
                    cw = cost(it["w"]["attempts"], it["st"]["whole"], **kw)
                    cs = cost(it["s"]["attempts"], it["st"]["sr"], **kw)
                    if name == "rewrite":
                        c += cw; s += it["w"]["passed_strict"]; intact_n += bool(it["w"]["intact"])
                    elif name == "search/replace":
                        c += cs; s += it["s"]["passed_strict"]; intact_n += bool(it["s"]["intact"])
                    else:
                        use_sr = bool(r["whole_G1"])
                        c += cw + (cs if use_sr else 0)
                        rr = it["s"] if use_sr else it["w"]
                        s += rr["passed_strict"]; intact_n += bool(rr["intact"])
                res[(name, sc)] = (c / max(1, s), s / len(g), intact_n / len(g))
        replaced = int(g.whole_G1.sum())
        line = f"  {model:14s} ({len(g)} items; guard replaces {replaced})"
        for name in ("rewrite", "search/replace", "guarded"):
            line += f"\n     {name:15s} success {res[(name, 'w1')][1]:.2f}, intact {res[(name, 'w1')][2]:.2f} | cost " + \
                    " ; ".join(f"{sc} x{res[(name, sc)][0] / res[('rewrite', sc)][0]:.2f}" for sc in SCENARIOS)
            out.append(dict(part="pipeline", model=model, plan=name, success=res[(name, "w1")][1], intact=res[(name, "w1")][2],
                            **{f"cost ratio {sc}": res[(name, sc)][0] / res[("rewrite", sc)][0] for sc in SCENARIOS}))
        print(line)
    _os.makedirs(ROOT + "/outputs", exist_ok=True)
    pd.DataFrame(out).to_csv(ROOT + "/outputs/guard_new_models.csv", index=False)


if __name__ == "__main__":
    main()
