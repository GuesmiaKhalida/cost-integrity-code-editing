"""14B, confirmation half: p-values of the four confirmatory hypotheses with Holm's correction, then pooled results.

Hypotheses: integrity (the whole file damages the surrounding code more often than search/replace, exact McNemar);
the planner (threshold frozen at 1,000 tokens) costs less than the whole file at w = 1; the planner is non-inferior
within 5 points; search/replace alone is non-inferior within 5 points on long files. Then the degradation of the
whole file from short to long files, and pooled descriptive results over both halves (100 tasks).
"""
import os as _os
ROOT = _os.environ.get("EDITPLAN_ROOT") or _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
exec(open(ROOT + "/analysis/long/planner_confirmation_14b.py").read().split("# ratio below 1 at w=1, confirmation")[0].replace("print(", "(lambda *a, **k: None)("))
from math import comb
def mcn(b, c):
    """Exact two-sided McNemar p-value."""
    n = b + c; return 1.0 if n == 0 else min(1, 2 * sum(comb(n, k) for k in range(0, min(b, c) + 1)) / 2 ** n)
its = items("confirmation"); tasks = sorted({i["task"] for i in its})
vals = []
for _ in range(8000):
    bs = rng.choice(len(tasks), len(tasks)); sub = [i for k in bs for i in its if i["task"] == tasks[k]]
    b = policy(sub, POL["always whole"]); t = policy(sub, POL[f"threshold {TAU}"])
    vals.append(((t[0] / t[1]) / (b[0] / b[1]), (t[1] - b[1]) / b[2]))
v = np.array(vals)
p_plan_ni = float(np.mean(v[:, 1] <= -0.05)); p_plan_cost = float(np.mean(v[:, 0] >= 1))
W, S, F, st = H["confirmation"]; P = sorted(W)
b = sum(W[p]["intact"] and not S[p]["intact"] for p in P); c = sum(S[p]["intact"] and not W[p]["intact"] for p in P)
d = []
for _ in range(8000):
    ps = [P[i] for i in rng.choice(50, 50)]; d.append(np.mean([S[p]["passed_strict"] - W[p]["passed_strict"] for p in ps]))
p_sr_ni = float(np.mean(np.array(d) <= -0.05))
fam = {"integrity (McNemar, whole file vs sr)": mcn(b, c), "planner: cost < whole file (w=1)": p_plan_cost,
       "planner: non-inferiority 5 points": p_plan_ni, "sr alone, long files: non-inferiority 5 points": p_sr_ni}
print("=== Holm, 4 confirmatory hypotheses (confirmation half)")
for i, (k, pv) in enumerate(sorted(fam.items(), key=lambda kv: kv[1])):
    thr = 0.05 / (len(fam) - i); print(f"  {k:52s} p = {pv:.4f} ; threshold {thr:.4f} -> {'confirmed' if pv <= thr else 'not confirmed'}")
# degradation of the whole file from short to long files, McNemar by half and pooled
tot = [0, 0]
for sh in ("exploration", "confirmation"):
    Wl = H[sh][0]; Pl = sorted(Wl)
    a = sum(W1[p.split('@')[0] + '::descriptive']["passed"] and not Wl[p]["passed_strict"] for p in Pl)
    bb = sum((not W1[p.split('@')[0] + '::descriptive']["passed"]) and Wl[p]["passed_strict"] for p in Pl)
    tot[0] += a; tot[1] += bb
    print(f"  whole file short -> long ({sh}): correct->wrong {a}, wrong->correct {bb}, McNemar p = {mcn(a, bb):.4f}")
print(f"  pooled: {tot[0]} against {tot[1]}, p = {mcn(*tot):.2e}")
# pooled results, 100 tasks, long files
import re, collections
nw = lambda c: [re.sub(r"\s+", "", l) for l in (c or "").replace("\r\n", "\n").split("\n") if l.strip()]
PRall = {p["pid"]: p for p in LF.load_long(ROOT + "/data/canitedit_long.jsonl", levels=[2000])}
rows = []
for sh in ("exploration", "confirmation"):
    W, S, F, st = H[sh]
    for p in sorted(W):
        def lost(X):
            """Lines of surrounding code lost by an answer."""
            out = collections.Counter(nw(X[p]["final_code"])); need = collections.Counter(l for pc in PRall[p]["padding"] for l in nw(pc))
            return sum(max(0, k - out[l]) for l, k in need.items())
        lw = lost(W)
        rows.append({"sh": sh, "w_strict": W[p]["passed_strict"], "s_strict": S[p]["passed_strict"], "w_tests": W[p]["passed_tests_only"], "s_tests": S[p]["passed_tests_only"],
                     "w_intact": W[p]["intact"], "s_intact": S[p]["intact"], "s_applied": S[p]["final_code"] is not None,
                     "w_damage": (not W[p]["intact"]) and lw > 0, "w_damage_tests": (not W[p]["intact"]) and lw > 0 and W[p]["passed_tests_only"],
                     "s_damage": S[p]["final_code"] is not None and not S[p]["intact"],
                     **{f"cw_{k}": ca(W[p]["attempts"], st["whole"], **kw) for k, kw in SC.items()},
                     **{f"cs_{k}": ca(S[p]["attempts"], st["sr"], **kw) for k, kw in SC.items()}})
R = pd.DataFrame(rows)
print(f"\n=== Pooled, 100 tasks, 2,000-token level: strict whole file {R.w_strict.mean():.2f}, sr {R.s_strict.mean():.2f} | tests only whole file {R.w_tests.mean():.2f}, sr {R.s_tests.mean():.2f}"
      f" | intact whole file {R.w_intact.mean():.2f}, sr {R.s_intact.mean():.2f} | actual damage whole file {R.w_damage.sum()} (of which {R.w_damage_tests.sum()} pass the tests), sr {R.s_damage.sum()}")
for k in SC:
    print(f"  cost per solved task sr / whole file ({k}): x{(R[f'cs_{k}'].sum() / R.s_strict.sum()) / (R[f'cw_{k}'].sum() / R.w_strict.sum()):.2f}")
