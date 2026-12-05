"""Short files: comparison of the four Qwen2.5-Coder sizes and DeepSeek-Coder-6.7B (logs of the short-file runs and CanItEdit data).

For each model: pass@1 of both formats and their paired difference, application rates, truncations, retries,
tokens, cost per solved task, completeness of the edits, static prompt prefix, exact streaming early abort,
oracle headroom and the "shortest reference output" selector, under three price scenarios.
Writes ``outputs/model_sizes.csv``.
"""
import os as _os
ROOT = _os.environ.get("EDITPLAN_ROOT") or _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys, re, json, glob, difflib, collections
sys.path.insert(0, ROOT + "/src")
import numpy as np, pandas as pd
import editfmt as E
from scipy.stats import binomtest

MODELS = {
    "1.5B": ROOT + "/results/short/qwen2.5-coder-1.5b-16bit/",
    "3B": ROOT + "/results/short/qwen2.5-coder-3b-16bit/",
    "7B": ROOT + "/results/short/qwen2.5-coder-7b-16bit/",
    "14B (4 bits)": ROOT + "/results/short/qwen2.5-coder-14b-4bit/",
    "DeepSeek 6.7B": ROOT + "/results/short/deepseek-coder-6.7b-16bit/",
    "Granite 8B": ROOT + "/results/short/granite-4.1-8b-16bit/",
    "Seed-Coder 8B": ROOT + "/results/short/seed-coder-8b-16bit/",
    "Mellum2 12B": ROOT + "/results/short/mellum2-12b-a2.5b-16bit/",
}
pq = pd.read_parquet(ROOT + "/data/canitedit/test-00000-of-00001.parquet")
PB = {p["pid"]: p for p in E.canitedit_rows_to_problems(pq.to_dict("records"))}

def load(d):
    """Load the whole/sr rows and the features of one model directory."""
    pick = lambda suf: [f for f in glob.glob(d + "*" + suf) if not f.split("/")[-1].startswith("smoke_")]
    fw, fs = pick("_whole.jsonl"), pick("_sr.jsonl")
    assert len(fw) == 1 and len(fs) == 1, (fw, fs)
    W = {r["pid"]: r for r in E.load_jsonl(fw[0])}
    S = {r["pid"]: r for r in E.load_jsonl(fs[0])}
    assert len(W) == len(S) == 202, (len(W), len(S))
    F = pd.read_csv(d + "features.csv").set_index("pid")
    return W, S, F

OPEN = re.compile(r"^[ \t]*<{5,9}[ \t]*SEARCH"); MID = re.compile(r"^[ \t]*={5,9}[ \t]*$"); END = re.compile(r"^[ \t]*>{5,9}[ \t]*REPLACE")
K = lambda x: x.strip()
def content(buf):
    """Lines of a partial SEARCH section without leading and trailing blank lines."""
    i, j = 0, len(buf)
    while i < j and not buf[i].strip(): i += 1
    while j > i and not buf[j - 1].strip(): j -= 1
    return buf[i:j]
def prefix_ok(cur, buf):
    """True if the partial SEARCH section can still match the current file."""
    c = content(buf)
    if not c: return True
    kc = [K(x) for x in c]; kcur = [K(x) for x in cur]; n = len(c)
    return any(kcur[i:i + n] == kc for i in range(len(cur) - n + 1))
def stream_abort(raw, before):
    """Character position where a streaming check against the current file stops the answer, or None."""
    cur = E.to_lines(before); state, buf, rep, pos = "out", [], [], 0
    for line in raw.split("\n"):
        pos += len(line) + 1
        if state == "out":
            if OPEN.match(line): state, buf = "search", []
            elif line.strip() in ("", E.FILENAME, "```python", "```"): pass
            else: return min(pos, len(raw))
        elif state == "search":
            if MID.match(line):
                _, err, _ = E.apply_sr(E.from_lines(cur), [(buf, [])], "lenient")
                if err: return min(pos, len(raw))
                state, rep = "replace", []
            elif OPEN.match(line) or END.match(line) or line.strip().startswith("```"): return min(pos, len(raw))
            else:
                buf.append(line)
                if not prefix_ok(cur, buf): return min(pos, len(raw))
        else:
            if END.match(line):
                new, err, _ = E.apply_sr(E.from_lines(cur), [(buf, rep)], "lenient")
                if err: return min(pos, len(raw))
                cur = E.to_lines(new); state = "out"
            elif OPEN.match(line) or MID.match(line): return min(pos, len(raw))
            else: rep.append(line)
    return None

norm = lambda t: [l.rstrip() for l in E.to_lines(t) if l.strip()]
def regions(a, b):
    """Changed line ranges (i1, i2) of ``a`` in the diff from ``a`` to ``b``."""
    return [(i1, i2) for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if tag != "equal"]
def complete(p, code, tol=1):
    """True if the edit touches every region changed by the reference (within ``tol`` lines)."""
    b = norm(PB[p]["before"]); g = regions(b, norm(PB[p]["after"])); m = regions(b, norm(code))
    return all(any(mi1 <= gi2 + tol and mi2 >= gi1 - tol for mi1, mi2 in m) for gi1, gi2 in g) if g else True

rng = np.random.default_rng(0)
def boot(P, task, fn, B=2000):
    """95% interval of ``fn`` by resampling tasks."""
    tasks = sorted(set(task.values())); by = {t: [p for p in P if task[p] == t] for t in tasks}
    vals = [fn([p for i in rng.integers(0, len(tasks), len(tasks)) for p in by[tasks[i]]]) for _ in range(B)]
    return np.percentile(vals, [2.5, 97.5])

def analyse(name, d):
    """All statistics of one model, as a dictionary of table rows."""
    W, S, F = load(d); P = sorted(set(W) & set(S)); task = {p: W[p]["task_id"] for p in P}
    R = {"model": name, "n": len(P)}
    m = lambda xs: float(np.mean(xs)) if len(xs) else float("nan")
    R["pass_whole"] = m([W[p]["passed"] for p in P]); R["pass_sr"] = m([S[p]["passed"] for p in P])
    lo, hi = boot(P, task, lambda ks: np.mean([S[k]["passed"] - W[k]["passed"] for k in ks]))
    R["diff_pass"] = f"{R['pass_sr'] - R['pass_whole']:+.3f} [{lo:+.3f}, {hi:+.3f}]"
    b = sum(W[p]["passed"] and not S[p]["passed"] for p in P); c = sum(S[p]["passed"] and not W[p]["passed"] for p in P)
    R["mcnemar"] = f"{b} vs {c}, p={binomtest(c, b + c).pvalue:.1e}" if b + c else "-"
    R["sr_applied_first"] = m([S[p]["attempts"][0]["ok"] for p in P]); R["sr_applied"] = m([S[p]["applied"] for p in P])
    R["sr_truncated"] = sum(a["finish"] == "length" for p in P for a in S[p]["attempts"])
    ap = [p for p in P if S[p]["applied"]]
    R["when_applied_whole"] = m([W[p]["passed"] for p in ap]); R["when_applied_sr"] = m([S[p]["passed"] for p in ap])
    re_ = [p for p in P if S[p]["n_attempts"] == 2]
    R["retries"] = f"{len(re_)} -> {sum(S[p]['applied'] for p in re_)} applied, {sum(S[p]['passed'] for p in re_)} passed, {sum(S[p]['attempts'][1]['input_tokens'] + S[p]['attempts'][1]['output_tokens'] for p in re_) / sum(S[p]['total_tokens'] for p in P):.0%} of the sr cost"
    R["tok_whole"] = m([W[p]["total_tokens"] for p in P]); R["tok_sr"] = m([S[p]["total_tokens"] for p in P])
    R["output_whole"] = m([W[p]["attempts"][0]["output_tokens"] for p in P]); R["output_sr_ok"] = m([S[p]["attempts"][0]["output_tokens"] for p in P if S[p]["attempts"][0]["ok"]])
    R["TPR_whole"] = sum(W[p]["total_tokens"] for p in P) / max(1, sum(W[p]["passed"] for p in P))
    R["TPR_sr"] = sum(S[p]["total_tokens"] for p in P) / max(1, sum(S[p]["passed"] for p in P))
    # completeness, on the problems where both formats apply
    both = [p for p in ap if W[p]["final_code"] is not None]
    cw = {p: complete(p, W[p]["final_code"]) for p in both}; cs = {p: complete(p, S[p]["final_code"]) for p in both}
    R["complete_whole"] = m(list(cw.values())); R["complete_sr"] = m(list(cs.values()))
    x = sum(cw[p] and not cs[p] for p in both); y = sum(cs[p] and not cw[p] for p in both)
    R["incomplete_sr_only_vs_whole_only"] = f"{x} vs {y}" + (f", p={binomtest(y, x + y).pvalue:.3f}" if x + y else "")
    bc = [p for p in both if cw[p] and cs[p]]
    R["both_complete_n"] = len(bc); R["both_complete_whole"] = m([W[p]["passed"] for p in bc]); R["both_complete_sr"] = m([S[p]["passed"] for p in bc])
    pcs = m([S[p]["passed"] for p in both if cs[p]]); pis = m([S[p]["passed"] for p in both if not cs[p]])
    R["sr_counterfactual"] = R["complete_whole"] * pcs + (1 - R["complete_whole"]) * (pis if not np.isnan(pis) else 0)
    R["sr_when_both_applied"] = m([S[p]["passed"] for p in both]); R["whole_when_both_applied"] = m([W[p]["passed"] for p in both])
    # static prompt prefix (instructions and example)
    st = {f: float(np.median([X[p]["attempts"][0]["input_tokens"] - F.loc[p, "before_tokens"] - F.loc[p, "instr_tokens"] for p in P])) for f, X in (("whole", W), ("sr", S))}
    R["prefix_whole_sr"] = f"{st['whole']:.0f} / {st['sr']:.0f}"
    # exact streaming early abort
    abt = {}
    for p in P:
        a = S[p]["attempts"][0]; cpos = stream_abort(a["raw"], PB[p]["before"])
        abt[p] = None if cpos is None else round(a["output_tokens"] * cpos / max(1, len(a["raw"])))
    ko = [p for p in P if not S[p]["attempts"][0]["ok"]]; okk = [p for p in P if S[p]["attempts"][0]["ok"]]
    R["abort_failures"] = f"{sum(abt[p] is not None for p in ko)}/{len(ko)}"
    R["abort_false_pos"] = f"{sum(abt[p] is not None for p in okk)} (of which passed {sum(abt[p] is not None and S[p]['passed'] for p in okk)})"
    spent = sum(S[p]["attempts"][0]["output_tokens"] for p in ko)
    R["abort_saving"] = 1 - sum(abt[p] if abt[p] is not None else S[p]["attempts"][0]["output_tokens"] for p in ko) / max(1, spent)
    def pol(name_, p, wt, cache=None):
        """(cost, passed) of a plan on problem p; ``cache`` is the price share of the cached static prefix."""
        Wp, Sp = W[p], S[p]; a0, aw = Sp["attempts"][0], Wp["attempts"][0]
        cin = lambda v, f: v if cache is None else v - st[f] + cache * st[f]
        cwh = cin(aw["input_tokens"], "whole") + wt * aw["output_tokens"]
        if name_ == "whole": return cwh, Wp["passed"]
        if name_ == "sr":
            return sum(cin(x["input_tokens"], "sr") if i == 0 else x["input_tokens"] for i, x in enumerate(Sp["attempts"])) + wt * Sp["output_tokens"], Sp["passed"]
        if name_ == "oracle":
            cands = [pol("whole", p, wt, cache), pol("sr", p, wt, cache)]; okc = [z for z in cands if z[1]]
            return min(okc) if okc else min(cands)
        if name_ == "oracle_iso":
            a, b2 = pol("whole", p, wt, cache), pol("sr", p, wt, cache)
            return min([a] + ([b2] if b2[1] >= a[1] else []), key=lambda z: z[0])
        if name_ == "shortest":
            return pol("sr", p, wt, cache) if F.loc[p, "gold_sr_shorter"] else pol("whole", p, wt, cache)
        # cascade without retry, with streaming early abort
        pass0 = Sp["passed"] and a0["ok"]
        t = a0["output_tokens"] if abt[p] is None else abt[p]
        cs_ = cin(a0["input_tokens"], "sr") + wt * t
        if abt[p] is None: return (cs_, pass0) if a0["ok"] else (cs_ + cwh, Wp["passed"])
        return cs_ + cwh, Wp["passed"]
    def tpr(nm, ks, wt, cache=None):
        """Cost per solved task of a plan over problems ks."""
        v = [pol(nm, k, wt, cache) for k in ks]; return sum(z[0] for z in v) / max(1, sum(z[1] for z in v))
    for wt, cache, lab in ((1, None, "w1"), (5, None, "w5"), (5, 0.1, "w5c")):
        base = tpr("whole", P, wt, cache)
        for nm in ("oracle", "oracle_iso"):
            G = 1 - tpr(nm, P, wt, cache) / base
            lo, hi = boot(P, task, lambda ks: 1 - tpr(nm, ks, wt, cache) / tpr("whole", ks, wt, cache), B=1000)
            R[f"G_{nm}_{lab}"] = f"{G:.1%} [{lo:.1%}, {hi:.1%}]"
        R[f"shortest_{lab}"] = f"x{tpr('shortest', P, wt, cache) / base:.2f} (pass {np.mean([pol('shortest', p, wt, cache)[1] for p in P]):.3f})"
        R[f"cascade_abort_{lab}"] = f"{tpr('cascade', P, wt, cache) / base - 1:+.0%} (pass {np.mean([pol('cascade', p, wt, cache)[1] for p in P]):.3f})"
    return R

if __name__ == "__main__":
    out = [analyse(n, d) for n, d in MODELS.items()]
    T = pd.DataFrame(out).set_index("model").T
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60); pd.set_option("display.max_rows", 100)
    print(T.to_string())
    T.to_csv(ROOT + "/outputs/model_sizes.csv")
