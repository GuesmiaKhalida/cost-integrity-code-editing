"""Short files, Qwen2.5-Coder-7B: exact replay of the streaming early abort on the logged first attempts.

Two variants: ``anchor`` (stop as soon as a SEARCH section can no longer match the current file, or the
markup breaks) and ``anchor+length`` (also stop once the output is longer than the file). Reports how many
failed attempts are stopped, the tokens saved, the applicable answers stopped by mistake, and the cost of
cascades with early abort under three price scenarios. Tokens are prorated by characters.
"""
import os as _os
ROOT = _os.environ.get("EDITPLAN_ROOT") or _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
exec(open(ROOT + "/analysis/short/load.py").read())
import re, numpy as np, collections
pq = pd.read_parquet(ROOT + "/data/canitedit/test-00000-of-00001.parquet")
PB = {p["pid"]: p for p in E.canitedit_rows_to_problems(pq.to_dict("records"))}
P = sorted(w)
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
    kc = [K(x) for x in c]; n = len(c)
    kcur = [K(x) for x in cur]
    return any(kcur[i:i + n] == kc for i in range(len(cur) - n + 1))

def stream_abort(raw, before, n_out, bound=None):
    """Exact stop of a streaming check against the current file. Returns (position, reason) or (None, None)."""
    cur = E.to_lines(before); state, buf, rep, pos = "out", [], [], 0
    for line in raw.split("\n"):
        pos += len(line) + 1
        if bound is not None and n_out * min(pos, len(raw)) / max(len(raw), 1) > bound:
            return min(pos, len(raw)), "length"
        if state == "out":
            if OPEN.match(line): state, buf = "search", []
            elif line.strip() in ("", E.FILENAME, "```python", "```"): pass
            else: return min(pos, len(raw)), "outside_block"
        elif state == "search":
            if MID.match(line):
                _, err, _ = E.apply_sr(E.from_lines(cur), [(buf, [])], "lenient")
                if err: return min(pos, len(raw)), ("not_unique" if err[0] == "not_unique" else "not_found")
                state, rep = "replace", []
            elif OPEN.match(line) or END.match(line) or line.strip().startswith("```"):
                return min(pos, len(raw)), "markup"
            else:
                buf.append(line)
                if not prefix_ok(cur, buf): return min(pos, len(raw)), "not_found"
        else:
            if END.match(line):
                new, err, _ = E.apply_sr(E.from_lines(cur), [(buf, rep)], "lenient")
                if err: return min(pos, len(raw)), "application"
                cur = E.to_lines(new); state = "out"
            elif OPEN.match(line) or MID.match(line): return min(pos, len(raw)), "markup"
            else: rep.append(line)
    return None, None

ab = {}
for p in P:
    a = s[p]["attempts"][0]
    for var, bound in (("anchor", None), ("anchor+length", F.loc[p, "before_tokens"])):
        c, why = stream_abort(a["raw"], PB[p]["before"], a["output_tokens"], bound)
        t = a["output_tokens"] if c is None else round(a["output_tokens"] * c / max(len(a["raw"]), 1))
        ab[(p, var)] = (c, why, t)

ok0 = [p for p in P if s[p]["attempts"][0]["ok"]]; ko0 = [p for p in P if not s[p]["attempts"][0]["ok"]]
for var in ("anchor", "anchor+length"):
    fp = [p for p in ok0 if ab[(p, var)][0] is not None]
    caught = [p for p in ko0 if ab[(p, var)][0] is not None]
    spent = sum(s[p]["attempts"][0]["output_tokens"] for p in ko0); kept = sum(ab[(p, var)][2] for p in ko0)
    print(f"[{var}] stops on applicable outputs: {len(fp)} {dict(collections.Counter(ab[(p, var)][1] for p in fp))}"
          f" (of which passing the tests: {sum(s[p]['passed'] for p in fp)})")
    print(f"   failed first attempts stopped: {len(caught)}/{len(ko0)} {dict(collections.Counter(ab[(p, var)][1] for p in caught))}")
    print(f"   output tokens of the failed attempts: {spent} -> {kept} ({1 - kept / spent:.1%} saved)")
    pos_frac = [ab[(p, var)][0] / len(s[p]['attempts'][0]['raw']) for p in caught]
    print(f"   median stop position in the output: {np.median(pos_frac):.0%}")

STATIC = {"whole": 436.0, "sr": 663.0}
def pol(name, p, wt, cache=None):
    """(cost, passed) of a plan on problem p; ``cache`` is the price share of the cached static prefix."""
    W_, S_ = w[p], s[p]; a0 = S_["attempts"][0]; aw = W_["attempts"][0]
    cin = lambda x, f: x if cache is None else x - STATIC[f] + cache * STATIC[f]
    cw = cin(aw["input_tokens"], "whole") + wt * aw["output_tokens"]
    if name == "always_whole": return cw, W_["passed"]
    pass0 = S_["passed"] and a0["ok"]
    if name == "cascade_no_retry":
        cs = cin(a0["input_tokens"], "sr") + wt * a0["output_tokens"]
        return (cs, pass0) if a0["ok"] else (cs + cw, W_["passed"])
    var = {"cascade_abort_anchor": "anchor", "cascade_abort_anchor_length": "anchor+length"}[name]
    c, why, t = ab[(p, var)]
    cs = cin(a0["input_tokens"], "sr") + wt * t
    if c is None: return (cs, pass0) if a0["ok"] else (cs + cw, W_["passed"])
    return cs + cw, W_["passed"]

names = ["always_whole", "cascade_no_retry", "cascade_abort_anchor", "cascade_abort_anchor_length"]
for label, wt, cache in (("w=1", 1, None), ("w=5", 5, None), ("w=5, prefix cached at 10%", 5, 0.1)):
    print(f"\n=== {label} ===")
    for n in names:
        v = [pol(n, p, wt, cache) for p in P]; tot = sum(x[0] for x in v); ns = sum(x[1] for x in v)
        if n == "always_whole": base = tot / ns
        print(f"  {n:30s} pass@1={ns/len(P):.3f}  mean cost={tot/len(P):8.1f}  TPR={tot/ns:8.1f} ({tot/ns/base - 1:+.1%})")
