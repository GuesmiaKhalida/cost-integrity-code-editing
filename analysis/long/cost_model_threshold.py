"""Threshold predicted by the cost model, with parameters measured on the exploration half.

For each format f (whole-file rewrite, search/replace) and file length n in tokens, the cost model is
    C_f(n) = in_f(n) + w * out_f(n) + q_f(n) * (in_f(n) + out_f(n) + delta_f + w * out_f(n)),
the cost of a first attempt plus the probability of an informed retry times the cost of that retry, whose input
repeats the first one and adds the rejected answer and an error message (delta_f tokens). With a cached prefix,
the static prefix of the first attempt is charged at 10% of its price. The cost per solved task is
K_f(n) = C_f(n) / p_f(n), where p_f is the success rate. For the fallback variant, a search/replace answer that
cannot be applied (probability 1 - a(n)) is followed by a whole-file rewrite.

Parameters: in_f and out_f are least-squares lines in n fitted on the first attempts; q_f, a and p_f are measured
on each length level and interpolated linearly in n between the median lengths of the levels; delta_f is the
median overhead of the logged retries. The predicted break-even length is the shortest length, between the
median lengths of the shortest and longest levels, from which K_sr(n) <= K_whole(n); the predicted threshold of
the planner is the shortest length from which K_sr(n) <= 0.8 K_whole(n) and p_sr(n) >= p_whole(n) - 5 points.
Lengths where a predicted success rate is below 5% are left out.

Part 1 fits the model on every level of the exploration half and gives 95% bootstrap intervals by task. Part 2
is an out-of-sample check for 14B: the model fitted on short files and 2,000 tokens only (the data available when
the threshold was fixed) predicts the cost ratio at the 1,000-token level, which is compared with the ratio
measured later on both halves. Writes ``outputs/cost_model_threshold.csv``.
"""
import os as _os, sys
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from planner_common import *

STEP = 10            # resolution of the predicted lengths, in tokens
MIN_SUCCESS = 0.05   # smallest predicted success rate for which a cost per solved task is computed


def first(r):
    """First attempt of a logged answer."""
    return r["attempts"][0]


def fit(items, crit, fallback):
    """Cost-model parameters of both formats fitted on ``items``."""
    levels = sorted({i["kind"] for i in items}, key=lambda k: np.median([i["L"] for i in items if i["kind"] == k]))
    med = np.array([np.median([i["L"] for i in items if i["kind"] == k]) for k in levels])
    n = np.array([i["L"] for i in items])
    par = dict(levels=levels, med=med, fallback=fallback)
    for f, key in (("whole", "w"), ("sr", "s")):
        R = [i[key] for i in items]
        par[f] = dict(
            inp=np.polyfit(n, [first(r)["input_tokens"] for r in R], 1),
            out=np.polyfit(n, [first(r)["output_tokens"] for r in R], 1),
            prefix=float(np.median([i["st"]["whole" if f == "whole" else "sr"] for i in items])),
            delta=float(np.median([r["attempts"][1]["input_tokens"] - first(r)["input_tokens"] - first(r)["output_tokens"]
                                   for r in R if r["n_attempts"] > 1] or [0.0])),
            q=np.array([np.mean([i[key]["n_attempts"] > 1 for i in items if i["kind"] == k]) for k in levels]),
            p=np.array([np.mean([ok(i, i[key], crit) for i in items if i["kind"] == k]) for k in levels]))
    par["applied"] = np.array([np.mean([i["s"]["applied_first"] for i in items if i["kind"] == k]) for k in levels])
    par["p_applied"] = np.array([np.mean([ok(i, i["s"], crit) for i in items if i["kind"] == k and i["s"]["applied_first"]] or [0.0]) for k in levels])
    return par


def interp(par, v, n):
    """Level-wise quantity ``v`` interpolated linearly in n between the median lengths of the levels."""
    return np.interp(n, par["med"], v)


def attempt_cost(g, n, w, cache, first_attempt):
    """Expected cost of one attempt of format parameters ``g`` at length n."""
    inp, out = np.polyval(g["inp"], n), np.polyval(g["out"], n)
    if not first_attempt:
        inp = inp + out + g["delta"]
    if cache is not None and first_attempt:
        inp = inp - (1 - cache) * g["prefix"]
    return inp + w * out


def per_solved(par, n, w=1, cache=None):
    """Predicted cost per solved task of rewriting and of search/replace (or of the fallback cascade) at length n,
    with the predicted success rates."""
    gw, gs = par["whole"], par["sr"]
    cw = attempt_cost(gw, n, w, cache, True) + interp(par, gw["q"], n) * attempt_cost(gw, n, w, cache, False)
    pw = interp(par, gw["p"], n)
    if not par["fallback"]:
        cs = attempt_cost(gs, n, w, cache, True) + interp(par, gs["q"], n) * attempt_cost(gs, n, w, cache, False)
        ps = interp(par, gs["p"], n)
    else:
        a = interp(par, par["applied"], n)
        cs = attempt_cost(gs, n, w, cache, True) + (1 - a) * cw
        ps = a * interp(par, par["p_applied"], n) + (1 - a) * pw
    return cw / np.maximum(pw, 1e-9), cs / np.maximum(ps, 1e-9), pw, ps


def thresholds(par, w=1, cache=None):
    """Predicted break-even length and predicted planner threshold (None when not reached within the range).
    Lengths where either predicted success rate is below ``MIN_SUCCESS`` are left out, because the cost per
    solved task is not defined there."""
    grid = np.arange(par["med"][0], par["med"][-1] + STEP, STEP)
    kw_, ks, pw, ps = per_solved(par, grid, w, cache)
    valid = np.minimum(pw, ps) >= MIN_SUCCESS
    if not valid.any():
        return None, None
    grid, kw_, ks, pw, ps = grid[valid], kw_[valid], ks[valid], pw[valid], ps[valid]
    def shortest(mask):
        """Shortest length from which ``mask`` holds up to the end of the range."""
        if not mask[-1]:
            return None
        k = len(mask) - 1
        while k > 0 and mask[k - 1]:
            k -= 1
        return float(grid[k])
    return shortest(ks <= kw_), shortest((ks <= MAX_RATIO * kw_) & (ps >= pw - MARGIN))


def show(v):
    """Length for printing."""
    return "not reached" if v is None else f"{v:.0f}"


def interval(vals, hi):
    """95% bootstrap interval of a length, counting 'not reached' as above the range."""
    x = np.array([hi + 1 if v is None else v for v in vals])
    lo_, hi_ = np.percentile(x, 2.5), np.percentile(x, 97.5)
    return f"[{lo_:.0f} ; {'above range' if hi_ > hi else f'{hi_:.0f}'}]" + (f", not reached in {np.mean(x > hi) * 100:.0f}% of resamples" if np.any(x > hi) else "")


rows = []
print("=== Part 1: cost model fitted on every level of the exploration half")
for model in MODELS:
    items = load_items(model, "exploration")
    boots = boot_samples(items, n=1000, seed=1)
    for crit in ("strict", "tests"):
        for var, fb in (("rule", False), ("rule+fallback", True)):
            par = fit(items, crit, fb)
            if crit == "strict" and var == "rule":
                print(f"\n  {model} | levels {', '.join(f'{k} (median {m:.0f} tokens)' for k, m in zip(par['levels'], par['med']))}")
                for f in ("whole", "sr"):
                    g = par[f]
                    print(f"    {f:5s} output = {g['out'][1]:.0f} + {g['out'][0]:.2f} n | retry rate by level {np.round(g['q'], 2).tolist()}"
                          f" | strict success by level {np.round(g['p'], 2).tolist()}")
            bpar = [fit(b, crit, fb) for b in boots]
            for sc, kw in SCENARIOS.items():
                be, th = thresholds(par, **kw)
                bt = [thresholds(b, **kw) for b in bpar]
                hi = par["med"][-1]
                print(f"    {crit:6s} {var:13s} {sc:8s} break-even {show(be):>11s} {interval([b[0] for b in bt], hi)}"
                      f" | planner threshold {show(th):>11s} {interval([b[1] for b in bt], hi)}")
                rows.append(dict(part="exploration fit", model=model, criterion=crit, variant=var, scenario=sc,
                                 break_even=be, planner_threshold=th, range_low=par["med"][0], range_high=hi))

print("\n=== Part 2: out-of-sample check, 14B, model fitted on short files and 2,000 tokens only")
fit_items = load_items("14B", "exploration", (2000,))
for crit in ("strict", "tests"):
    par = fit(fit_items, crit, False)
    for sc, kw in SCENARIOS.items():
        for half in ("exploration", "confirmation"):
            sub = [i for i in load_items("14B", half, (1000,)) if i["kind"] == "L1000"]
            n = float(np.median([i["L"] for i in sub]))
            kw_, ks, pw, ps = per_solved(par, np.array([n]), **kw)
            cw, sw = evaluate(sub, lambda i: False, False, crit, **kw)
            cs, ss = evaluate(sub, lambda i: True, False, crit, **kw)
            print(f"  {crit:6s} {sc:8s} 1,000-token level, {half:12s} (median {n:.0f} tokens): predicted x{(ks / kw_)[0]:.2f},"
                  f" success {pw[0]:.2f} -> {ps[0]:.2f} | measured x{cs / cw:.2f}, success {sw:.2f} -> {ss:.2f}")
            rows.append(dict(part="out-of-sample L1000", model="14B", criterion=crit, scenario=sc, half=half,
                             predicted_ratio=(ks / kw_)[0], measured_ratio=cs / cw, predicted_success_whole=pw[0], predicted_success_sr=ps[0],
                             measured_success_whole=sw, measured_success_sr=ss))
    be, th = thresholds(par, **SCENARIOS["w1"])
    print(f"  {crit:6s} w1       predicted break-even {show(be)} tokens, predicted planner threshold {show(th)} tokens")

pd.DataFrame(rows).to_csv(ROOT + "/outputs/cost_model_threshold.csv", index=False)
