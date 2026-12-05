"""Short files, Qwen2.5-Coder-7B: cost decomposition and the "shortest reference output" criterion (H3).

Reports the prompt overhead of search/replace, output lengths, retries, correctness once applied (by number of
reference blocks and by instruction style), and compares always rewriting with a selector that picks the format
whose reference output is shortest.
"""
import os as _os
ROOT = _os.environ.get("EDITPLAN_ROOT") or _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
exec(open(ROOT + "/analysis/short/load.py").read())
import numpy as np, collections
P = sorted(w)
m = lambda xs: float(np.mean(xs)) if len(xs) else float("nan")
a0 = lambda r: r["attempts"][0]
print("First-attempt input: whole %.0f, sr %.0f (instruction and example overhead %.0f tokens)" % (
    m([a0(w[p])["input_tokens"] for p in P]), m([a0(s[p])["input_tokens"] for p in P]),
    m([a0(s[p])["input_tokens"] - a0(w[p])["input_tokens"] for p in P])))
print("First-attempt output: whole %.0f, sr %.0f ; sr without the 6 truncated outputs: %.0f" % (
    m([a0(w[p])["output_tokens"] for p in P]), m([a0(s[p])["output_tokens"] for p in P]),
    m([a0(s[p])["output_tokens"] for p in P if a0(s[p])["finish"] != "length"])))
ok1 = [p for p in P if a0(s[p])["ok"]]
print("sr output applied at the first attempt vs minimal reference blocks: %.0f vs %.0f tokens (ratio %.2f)" % (
    m([a0(s[p])["output_tokens"] for p in ok1]), m([F.loc[p, "gold_sr_tokens"] for p in ok1]),
    m([a0(s[p])["output_tokens"] for p in ok1]) / m([F.loc[p, "gold_sr_tokens"] for p in ok1])))
re = [p for p in P if s[p]["n_attempts"] == 2]
print(f"sr retries: {len(re)}, recovered {sum(s[p]['applied'] for p in re)}, passing the tests {sum(s[p]['passed'] for p in re)} ; "
      f"tokens spent on retries: {sum(s[p]['attempts'][1]['input_tokens'] + s[p]['attempts'][1]['output_tokens'] for p in re)}"
      f" ({sum(s[p]['attempts'][1]['input_tokens'] + s[p]['attempts'][1]['output_tokens'] for p in re) / sum(s[p]['total_tokens'] for p in P):.1%} of the total sr cost)")
ap = [p for p in P if s[p]["applied"]]
print(f"\nOn the {len(ap)} problems where sr applies: whole passes {m([w[p]['passed'] for p in ap]):.3f}, sr passes {m([s[p]['passed'] for p in ap]):.3f}")
for lab, cond in (("1 reference block", lambda p: F.loc[p, 'gold_hunks'] == 1), ("2 or more blocks", lambda p: F.loc[p, 'gold_hunks'] >= 2)):
    q = [p for p in ap if cond(p)]
    print(f"  {lab:20s} n={len(q):3d}  whole {m([w[p]['passed'] for p in q]):.3f}  sr {m([s[p]['passed'] for p in q]):.3f}")
for lab, cond in (("descriptive instruction", lambda p: p.endswith('descriptive')), ("lazy instruction", lambda p: p.endswith('lazy'))):
    q = [p for p in P if cond(p)]
    print(f"  {lab:22s} n={len(q):3d}  whole {m([w[p]['passed'] for p in q]):.3f}  sr {m([s[p]['passed'] for p in q]):.3f}  sr applied {m([s[p]['applied'] for p in q]):.3f}")
# H3
print("\n=== H3: choosing the format whose reference output is shortest ===")
print(f"share of problems where the reference diff is shorter: {F.loc[P, 'gold_sr_shorter'].mean():.3f}")
for wt in (1.0, 5.0):
    c = lambda r: r["input_tokens"] + wt * r["output_tokens"]
    pick = {p: (s[p] if F.loc[p, "gold_sr_shorter"] else w[p]) for p in P}
    for name, d in (("always_whole", {p: w[p] for p in P}), ("shortest_reference", pick)):
        tot = sum(c(d[p]) for p in P); ns = sum(d[p]["passed"] for p in P)
        print(f"  w={wt:g} {name:22s} pass@1={ns/len(P):.3f}  mean cost={tot/len(P):8.1f}  TPR={tot/ns:8.1f}")
sh = [p for p in P if F.loc[p, "gold_sr_shorter"]]
cheaper = sum(1 for p in sh if s[p]["passed"] and s[p]["total_tokens"] < w[p]["total_tokens"])
print(f"Among the {len(sh)} problems where the reference diff is shorter, sr was actually cheaper AND passed in {cheaper} cases ({cheaper/len(sh):.1%})")
print(f"  ... sr cheaper than whole in total tokens (passed or not): {sum(1 for p in sh if s[p]['total_tokens'] < w[p]['total_tokens'])} cases")
