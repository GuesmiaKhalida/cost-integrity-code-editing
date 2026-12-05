"""Cost floor of the output formats, computed on the reference solutions only (no model output).

For each problem: minimal output tokens of the whole file (gold_whole_tokens), of minimal search/replace
(gold_sr_tokens), and of a format that rewrites the definitions touched by the reference entirely, at two
granularities:
  - function: the innermost function or method containing each changed line (otherwise the module-level statement);
  - module level: the whole top-level definition (an entire class for a changed method).
Tokens are prorated by characters with the token/character ratio of the whole file of the same problem. Long files:
the surrounding code is never touched, so the sr and function floors stay those of the short file and only the
whole file grows.
"""
import os as _os
ROOT = _os.environ.get("EDITPLAN_ROOT") or _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys, ast, json
sys.path.insert(0, ROOT + "/analysis/offline")
from common import *

def units(code):
    """Line spans of the top-level statements and of every function (decorators included)."""
    tree = ast.parse(code)
    top = [(n.lineno - 1, n.end_lineno) for n in tree.body]
    funcs = [(n.lineno - 1 - len(getattr(n, "decorator_list", [])), n.end_lineno) for n in ast.walk(tree)
             if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    return top, funcs

def floor_chars(before, after):
    """Characters of the function-level, module-level and whole-file outputs of the reference edit."""
    al = E.to_lines(after); bl = E.to_lines(before)
    top, funcs = units(after)
    changed = set()
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, bl, al, autojunk=False).get_opcodes():
        if tag == "equal": continue
        changed.update(range(j1, j2) if j2 > j1 else [min(j1, len(al) - 1)])
    def pick(spans, line):
        """Innermost span containing a line."""
        inside = [s for s in spans if s[0] <= line < s[1]]
        return min(inside, key=lambda s: s[1] - s[0]) if inside else None
    sel_f, sel_t = set(), set()
    for l in changed:
        f = pick(funcs, l) or pick(top, l) or (l, l + 1); sel_f.add(f)
        t = pick(top, l) or (l, l + 1); sel_t.add(t)
    def dedup(sel):
        """Drop spans contained in another selected span."""
        return {s for s in sel if not any(o != s and o[0] <= s[0] and s[1] <= o[1] for o in sel)}
    txt = lambda sel: "\n\n".join("\n".join(al[a:b]) for a, b in sorted(dedup(sel)))
    wrap = lambda body: E.FILENAME + "\n```python\n" + body + "\n```\n"
    return len(wrap(txt(sel_f))), len(wrap(txt(sel_t))), len(E.format_whole(after))

W, S, F = load("7B")
rows = []
for p in sorted(W):
    pb = PB[p]
    try: cf, ct, cw = floor_chars(pb["before"], pb["after"])
    except SyntaxError: continue
    r = F.loc[p, "gold_whole_tokens"] / cw
    rows.append({"pid": p, "task": W[p]["task_id"], "whole": F.loc[p, "gold_whole_tokens"], "sr": F.loc[p, "gold_sr_tokens"],
                 "function": cf * r, "module": ct * r, "before_tokens": F.loc[p, "before_tokens"]})
D = pd.DataFrame(rows); D = D[D.pid.str.endswith("::descriptive")]   # the floor does not depend on the instruction style
q = lambda s: f"{s.median():.0f} (mean {s.mean():.0f})"
print(f"short files, {len(D)} tasks: minimal output tokens, median")
for c in ("whole", "sr", "function", "module"): print(f"  {c:9s} {q(D[c])}")
for c in ("sr", "function", "module"):
    print(f"  {c:9s} / whole file: median {np.median(D[c] / D.whole):.2f} ; shorter than the whole file in {np.mean(D[c] < D.whole):.0%} of the tasks")
big = D[D.before_tokens >= 600]
print(f"  files >= 600 tokens ({len(big)}): function / whole {np.median(big.function / big.whole):.2f}, sr / whole {np.median(big.sr / big.whole):.2f}")
print(f"  function / sr: median {np.median(D.function / D.sr):.2f}")
# long files
L = [json.loads(l) for l in open(ROOT + "/data/canitedit_long.jsonl")]
Dd = D.set_index("task")
for lev in (1000, 2000):
    rr = []
    for rec in L:
        if rec["level"] != lev or rec["task_id"] not in Dd.index: continue
        d = Dd.loc[rec["task_id"]]
        whole_long = d.whole * len(E.format_whole(rec["after"])) / len(E.format_whole(PB[rec["task_id"] + "::descriptive"]["after"]))
        rr.append({"sr": d.sr / whole_long, "function": d.function / whole_long, "module": d.module / whole_long, "whole": whole_long})
    R = pd.DataFrame(rr)
    print(f"level {lev} ({len(R)} tasks): whole file ~{R.whole.median():.0f} tokens ; ratio to the whole file, median: "
          f"sr {R.sr.median():.2f}, function {R.function.median():.2f}, module {R.module.median():.2f}")
