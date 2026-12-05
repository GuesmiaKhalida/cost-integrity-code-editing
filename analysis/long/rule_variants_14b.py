"""14B: the length-threshold rule under each success criterion, with and without fallback, and threshold sweeps.

Part 1 evaluates, on the confirmation set (50 tasks at three lengths, 150 items), four policies: always rewrite,
always search/replace, the rule as confirmed (search/replace above 1,000 tokens, with the logged informed retry)
and the rule with a fallback to a whole-file rewrite without retry when the first search/replace attempt cannot be
applied. Success on long files is judged by the strict criterion and by the tests alone. Part 2 sweeps the
threshold on the exploration half, first with the lengths available when the threshold was fixed (short files and
the 2,000-token level), then with the 1,000-token level added. Writes ``outputs/rule_variants_14b.csv``.
"""
import os as _os
ROOT = _os.environ.get("EDITPLAN_ROOT") or _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys
sys.path[:0] = [ROOT + "/src", ROOT + "/analysis/offline"]
import numpy as np, pandas as pd, editfmt as E
from common import load_dir

TAU, MARGIN = 1000, 0.05
SC = {"w1": dict(w=1), "w5": dict(w=5), "w5 cache": dict(w=5, cache=0.1)}


def prefix(X, F):
    """Median number of input tokens of the static prompt prefix."""
    return float(np.median([X[p]["attempts"][0]["input_tokens"] - F.loc[p, "before_tokens"] - F.loc[p, "instr_tokens"] for p in X]))


def cost(atts, s, w=1, cache=None):
    """Cost of a list of attempts; with ``cache``, the static prefix of the first attempt is discounted."""
    return sum((a["input_tokens"] - (1 - cache) * s if (cache is not None and i == 0) else a["input_tokens"]) + w * a["output_tokens"]
               for i, a in enumerate(atts))


def items_for(half, levels):
    """Items (one task at one length) of a half: short files plus the requested long-file levels."""
    W1, S1, F1 = load_dir(ROOT + "/results/short/qwen2.5-coder-14b-4bit")
    st1 = {"whole": prefix(W1, F1), "sr": prefix(S1, F1)}
    items = []
    for L in levels:
        d = f"{ROOT}/results/long/qwen2.5-coder-14b-4bit_L{L}_{half}"
        tag = "long_" + _os.path.basename(d)
        W = {r["pid"]: r for r in E.load_jsonl(f"{d}/{tag}_whole.jsonl")}
        S = {r["pid"]: r for r in E.load_jsonl(f"{d}/{tag}_sr.jsonl")}
        F = pd.read_csv(f"{d}/features_long.csv").set_index("pid")
        st = {"whole": prefix(W, F), "sr": prefix(S, F)}
        for p in W:
            items.append(dict(task=p.split("@")[0], kind=f"L{L}", L=float(F.loc[p, "before_tokens"]), w=W[p], s=S[p], st=st, long=True))
    for t in sorted({i["task"] for i in items}):
        p = t + "::descriptive"
        items.append(dict(task=t, kind="short", L=float(F1.loc[p, "before_tokens"]), w=W1[p], s=S1[p], st=st1, long=False))
    return items


def ok(it, r, crit):
    """Success of one answer: tests on short files; strict or test-only success on long files."""
    if not it["long"]:
        return bool(r["passed"])
    return bool(r["passed_tests_only"] if crit == "tests" else r["passed_strict"])


def outcome(it, pol, crit, tau=TAU, **kw):
    """(cost, success) of one item under a policy."""
    use_sr = pol == "sr" or (pol in ("rule", "rule+fallback") and it["L"] >= tau)
    if not use_sr:
        return cost(it["w"]["attempts"], it["st"]["whole"], **kw), ok(it, it["w"], crit)
    s = it["s"]
    if pol != "rule+fallback":
        return cost(s["attempts"], it["st"]["sr"], **kw), ok(it, s, crit)
    c0 = cost(s["attempts"][:1], it["st"]["sr"], **kw)
    if s["applied_first"]:
        return c0, ok(it, s, crit)
    return c0 + cost(it["w"]["attempts"], it["st"]["whole"], **kw), ok(it, it["w"], crit)


def summary(its, pol, crit, tau=TAU, **kw):
    """(cost per solved task, success rate) of a policy over items."""
    r = [outcome(i, pol, crit, tau, **kw) for i in its]
    s = sum(x for _, x in r)
    return sum(c for c, _ in r) / max(1, s), s / len(r)


rows = []
items = items_for("confirmation", (1000, 2000))
tasks = sorted({i["task"] for i in items})
by_task = {t: [i for i in items if i["task"] == t] for t in tasks}
rng = np.random.default_rng(0)
boots = [[i for k in rng.choice(len(tasks), len(tasks)) for i in by_task[tasks[k]]] for _ in range(4000)]
print(f"=== Part 1: confirmation set, {len(tasks)} tasks, {len(items)} items, threshold {TAU} tokens")
for crit in ("strict", "tests"):
    base = {k: summary(items, "whole", crit, **kw) for k, kw in SC.items()}
    print(f"  long files judged by {crit}: always rewrite success {base['w1'][1]:.3f}")
    for pol in ("sr", "rule", "rule+fallback"):
        line = f"    {pol:14s} success {summary(items, pol, crit)[1]:.3f}"
        row = dict(part="confirmation", criterion=crit, policy=pol, success=summary(items, pol, crit)[1])
        for k, kw in SC.items():
            r = summary(items, pol, crit, **kw)[0] / base[k][0]
            v = np.array([summary(b, pol, crit, **kw)[0] / summary(b, "whole", crit, **kw)[0] for b in boots]) if k == "w1" else None
            line += f" | {k} x{r:.2f}" + (f" [{np.percentile(v, 2.5):.2f} ; {np.percentile(v, 97.5):.2f}] P(ratio >= 1) = {np.mean(v >= 1):.4f}" if v is not None else "")
            row[f"ratio_{k}"] = r
        d = np.array([summary(b, pol, crit)[1] - summary(b, "whole", crit)[1] for b in boots])
        diff = summary(items, pol, crit)[1] - base["w1"][1]
        line += f" | success difference {diff * 100:+.1f} points [{np.percentile(d, 2.5) * 100:+.1f} ; {np.percentile(d, 97.5) * 100:+.1f}], P(diff <= -5 points) = {np.mean(d <= -MARGIN):.4f}"
        print(line)
        rows.append(dict(row, diff=diff))
    for kind in ("short", "L1000", "L2000"):
        sub = [i for i in items if i["kind"] == kind]
        b = summary(sub, "whole", crit)
        print(f"      {kind:6s} rule x{summary(sub, 'rule', crit)[0] / b[0]:.2f} (success {summary(sub, 'rule', crit)[1]:.2f}) | rule+fallback x{summary(sub, 'rule+fallback', crit)[0] / b[0]:.2f} (success {summary(sub, 'rule+fallback', crit)[1]:.2f}) | always rewrite success {b[1]:.2f}")

print("\n=== Part 2: threshold sweep on the exploration half (strict success on long files)")
for label, levels in (("data available when the threshold was fixed: short + 2,000 tokens", (2000,)), ("all lengths: short + 1,000 + 2,000 tokens", (1000, 2000))):
    its = items_for("exploration", levels)
    print(f"  {label} ({len(its)} items)")
    bw = {k: summary(its, "whole", "strict", **kw) for k, kw in SC.items()}
    for tau in (0, 250, 500, 750, 1000, 1250, 1500, 1750, 2000, float("inf")):
        cw1, sw = summary(its, "rule", "strict", tau, **SC["w1"])
        c5 = summary(its, "rule", "strict", tau, **SC["w5 cache"])[0]
        n_sr = sum(i["L"] >= tau for i in its)
        admissible = sw >= bw["w1"][1] - MARGIN
        print(f"    tau {tau:>6} | routed to sr {n_sr:3d} | success {sw:.3f} (always rewrite {bw['w1'][1]:.3f}) {'admissible' if admissible else 'outside margin'} | cost w1 x{cw1 / bw['w1'][0]:.2f}, w5 cache x{c5 / bw['w5 cache'][0]:.2f}")
        rows.append(dict(part="sweep " + label, tau=tau, routed=n_sr, success=sw, ratio_w1=cw1 / bw["w1"][0], ratio_w5_cache=c5 / bw["w5 cache"][0], admissible=admissible))
pd.DataFrame(rows).to_csv(ROOT + "/outputs/rule_variants_14b.csv", index=False)
