"""The planner as a procedure: calibrate a length threshold per model and price scenario, then apply it unchanged.

Algorithm (one model, one price scenario, one success criterion):
  1. Calibration, on the exploration half only. Log both formats on every item of each length level (short files,
     about 1,000 and about 2,000 tokens). A level favours search/replace when its cost per solved task there is at
     most 0.8 times that of rewriting and its success rate at most 5 points lower (the decision criteria fixed
     before the long-file results). The threshold tau is placed below the shortest level from which every longer
     level favours search/replace, at the smallest value of a 250-token grid above every file of the shorter
     levels; tau = never when the longest level does not favour search/replace.
  2. Decision, for a new file: search/replace if the file has at least tau tokens, otherwise rewrite.
  3. Execution: the verifier checks every answer before it is applied; the logged plan allows one informed retry;
     the fallback variant replaces a search/replace answer that cannot be applied by a whole-file rewrite.

Part 1 runs the calibration for every model, price scenario, success criterion and execution variant; for 14B it
also runs it on the data available when the threshold of the confirmatory analysis was fixed (short files and
2,000 tokens). Part 2 applies each calibrated threshold, unchanged, to the confirmation half, with bootstrap
intervals by task. Part 3 is a sensitivity analysis: a fine-grained sweep that picks, among thresholds losing at
most 5 points, the one of lowest cost per solved task on the mixture of lengths, and its transfer to the
confirmation half. Writes ``outputs/calibration_procedure.csv``.
"""
import os as _os, sys
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from planner_common import *

VARIANTS = {"rule": False, "rule+fallback": True}
CRITERIA = ("strict", "tests")
rows = []
EXPLORATION = {m: load_items(m, "exploration") for m in MODELS}
CONFIRMATION = {m: load_items(m, "confirmation") for m in ("14B", "7B")}
BOOTS = {m: boot_samples(CONFIRMATION[m], n=2000) for m in CONFIRMATION}


def transfer(model, tau, fb, crit, kw):
    """Cost ratio and success difference of a threshold plan against rewriting on the confirmation half, with
    95% bootstrap intervals by task."""
    items, plan, never = CONFIRMATION[model], threshold_plan(tau), (lambda i: False)
    c, s = evaluate(items, plan, fb, crit, **kw)
    c0, s0 = evaluate(items, never, fb, crit, **kw)
    if tau == float("inf"):
        return dict(ratio=1.0, success=s0, rewrite_success=s0)
    pairs = [(evaluate(b, plan, fb, crit, **kw), evaluate(b, never, fb, crit, **kw)) for b in BOOTS[model]]
    rat = np.array([a[0] / b[0] for a, b in pairs])
    dif = np.array([a[1] - b[1] for a, b in pairs])
    return dict(ratio=c / c0, ratio_low=np.percentile(rat, 2.5), ratio_high=np.percentile(rat, 97.5), success=s, rewrite_success=s0,
                diff=s - s0, diff_low=np.percentile(dif, 2.5), diff_high=np.percentile(dif, 97.5))


def show(t):
    """One line of transfer results."""
    if "diff" not in t:
        return f"identical to always rewriting (success {t['success']:.2f})"
    return (f"cost x{t['ratio']:.2f} [{t['ratio_low']:.2f} ; {t['ratio_high']:.2f}] | success {t['success']:.2f} vs {t['rewrite_success']:.2f},"
            f" difference {100 * t['diff']:+.1f} points [{100 * t['diff_low']:+.1f} ; {100 * t['diff_high']:+.1f}]")


print("=== Part 1: calibration by length level on the exploration half")
setups = [("14B", None, "short + 1,000 + 2,000 tokens"), ("14B", (2000,), "short + 2,000 tokens (data available when the threshold was fixed)"),
          ("7B", None, "short + 2,000 tokens"), ("DeepSeek-6.7B", None, "short + 2,000 tokens")]
calibrated = {}
for model, levels, label in setups:
    items = EXPLORATION[model] if levels is None else load_items(model, "exploration", levels)
    print(f"\n  {model} | {label} | {len(items)} items")
    for crit in CRITERIA:
        for var, fb in VARIANTS.items():
            for sc, kw in SCENARIOS.items():
                tau, table = calibrate_levels(items, fb, crit, **kw)
                lv = " ; ".join(f"{t['level']} x{t['ratio']:.2f} {100 * t['diff']:+.0f} pts{' *' if t['favours'] else ''}" for t in table)
                print(f"    {crit:6s} {var:13s} {sc:8s} tau {fmt_tau(tau):>5s} | {lv}")
                rows.append(dict(part="calibration by level", model=model, data=label, criterion=crit, variant=var, scenario=sc, tau=tau,
                                 levels=lv))
                if levels is None:
                    calibrated[(model, crit, var, sc)] = tau
print("    (* = the level favours search/replace: cost at most x0.80 and success at most 5 points lower)")

print("\n=== Part 2: calibrated thresholds applied unchanged to the confirmation half")
for model in CONFIRMATION:
    print(f"\n  {model} | {len(CONFIRMATION[model])} items")
    for crit in CRITERIA:
        for var, fb in VARIANTS.items():
            for sc, kw in SCENARIOS.items():
                tau = calibrated[(model, crit, var, sc)]
                t = transfer(model, tau, fb, crit, kw)
                print(f"    {crit:6s} {var:13s} {sc:8s} tau {fmt_tau(tau):>5s} | {show(t)}")
                rows.append(dict(part="confirmation, calibration by level", model=model, criterion=crit, variant=var, scenario=sc, tau=tau, **t))

print("\n=== Part 3 (sensitivity): fine-grained sweep, lowest cost per solved task among thresholds losing at most 5 points")
for model in MODELS:
    print(f"\n  {model} | exploration: {len(EXPLORATION[model])} items")
    for crit in CRITERIA:
        for var, fb in (("rule", False),):
            for sc, kw in SCENARIOS.items():
                tau, plateau, table, base_succ = calibrate_sweep(EXPLORATION[model], fb, crit, **kw)
                r = next(t for t in table if t["tau"] == tau)
                span = fmt_tau(min(plateau)) if len(plateau) == 1 else f"{fmt_tau(min(plateau))}-{fmt_tau(max(plateau))}"
                line = f"    {crit:6s} {var:5s} {sc:8s} tau {fmt_tau(tau):>5s} (plateau {span:>10s}) | exploration x{r['ratio']:.2f}, success {r['success']:.2f} vs {base_succ:.2f}"
                row = dict(part="sensitivity: sweep", model=model, criterion=crit, variant=var, scenario=sc, tau=tau,
                           plateau_low=min(plateau), plateau_high=max(plateau), exploration_ratio=r["ratio"], exploration_success=r["success"])
                if model in CONFIRMATION:
                    t = transfer(model, tau, fb, crit, kw)
                    line += f"\n{'':40s}confirmation {show(t)}"
                    row.update({"confirmation_" + k: v for k, v in t.items()})
                print(line)
                rows.append(row)

pd.DataFrame(rows).to_csv(ROOT + "/outputs/calibration_procedure.csv", index=False)
