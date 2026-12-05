"""Reference-free integrity guard for whole-file rewrites, and its evaluation on the logged long-file answers.

The guard uses only what a deployed editing tool has: the original file, the instruction and the model's answer. It
does not know which part of the file is the target of the edit. Two rules are defined:

  G1 (primary):   the answer does not parse, or a name bound at the top level of the original file (function, class,
                  import or assigned variable) is missing from the answer and is not mentioned in the instruction.
  G3 (secondary): G1, or at least two top-level statements of the original file whose names are not mentioned in
                  the instruction are changed in the answer (comparison ignoring whitespace).

The evaluation labels an answer as damaged when its surrounding code is not intact (strict criterion), and as a
massive deletion when it loses at least 10 lines of surrounding code. It reports, for every logged run, the share of
damaged answers that each rule flags (overall, for massive deletions, for other changes, and for damaged answers that
pass the tests) and the share of intact answers that it flags (false alarms), for whole-file answers and, as a check,
for applied search/replace answers. Writes ``outputs/integrity_guard.csv``.
"""
import os as _os
ROOT = _os.environ.get("EDITPLAN_ROOT") or _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import ast, collections, glob, json, re
import pandas as pd

DELETION_LINES = 10
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _norm_lines(code):
    """Non-blank lines of ``code`` with all whitespace removed."""
    return [re.sub(r"\s+", "", l) for l in (code or "").replace("\r\n", "\n").split("\n") if l.strip()]


def top_level_statements(code):
    """Names bound at the top level of ``code``, each with the whitespace-free source of its statement.

    Returns ``None`` if the code does not parse.
    """
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return None
    lines = code.split("\n")
    out = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names = [node.name]
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [(a.asname or a.name).split(".")[0] for a in node.names]
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names = [t.id for t in targets if isinstance(t, ast.Name)]
        else:
            continue
        source = "".join(re.sub(r"\s+", "", l) for l in lines[node.lineno - 1:node.end_lineno])
        for name in names:
            out[name] = source
    return out


def guard_signals(original, instruction, answer):
    """Signals of the guard for one answer: parse failure, missing and changed top-level statements whose names
    the instruction does not mention, and the share of original lines missing from the answer."""
    before, after = top_level_statements(original), top_level_statements(answer or "")
    named = set(_IDENT.findall(instruction))
    kept = collections.Counter(_norm_lines(answer))
    orig = collections.Counter(_norm_lines(original))
    lost = sum(max(0, k - kept[l]) for l, k in orig.items())
    signals = {"parse_error": after is None, "lost_line_share": lost / max(1, sum(orig.values()))}
    if after is None or before is None:
        signals.update(missing_unnamed=0, changed_unnamed=0)
        return signals
    signals["missing_unnamed"] = sum(n not in after and n not in named for n in before)
    signals["changed_unnamed"] = sum(n in after and after[n] != before[n] and n not in named for n in before)
    return signals


def guard_flags(signals):
    """Decisions of the two rules (True = the answer is flagged as possibly damaging unrequested code)."""
    g1 = bool(signals["parse_error"] or signals["missing_unnamed"] > 0)
    return {"G1": g1, "G3": bool(g1 or signals["changed_unnamed"] >= 2)}


def evaluate():
    """Rows (one per applied answer of every logged long-file run) with labels, signals and flags."""
    raw = {}
    for path in ("/data/canitedit_long.jsonl", "/data/canitedit_long_L500.jsonl"):   # 1,000/2,000-token and 500-token levels
        for line in open(ROOT + path):
            r = json.loads(line)
            raw[r["full_name"]] = r
    rows = []
    for d in sorted(glob.glob(ROOT + "/results/long/*/")):
        run = _os.path.basename(d.rstrip("/"))
        if not re.search(r"_L\d+_(exploration|confirmation)$", run):
            continue   # repeated runs and prompt variants (suffix after the half) are analysed in sensitivity_runs.py
        for fmt in ("whole", "sr"):
            for line in open(glob.glob(f"{d}*_{fmt}.jsonl")[0]):
                r = json.loads(line)
                if r["final_code"] is None:
                    continue
                pr = raw[r["pid"].split("::")[0]]
                kept = collections.Counter(_norm_lines(r["final_code"]))
                lost = sum(sum(max(0, k - kept[l]) for l, k in collections.Counter(_norm_lines(p)).items()) for p in pr["padding"])
                s = guard_signals(pr["before"], pr["instruction_descriptive"], r["final_code"])
                rows.append(dict(run=run, fmt=fmt, pid=r["pid"], damaged=not r["intact"], deletion=lost >= DELETION_LINES,
                                 tests=bool(r["passed_tests_only"]), **s, **guard_flags(s)))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    D = evaluate()
    out = []
    for (run, fmt), g in D.groupby(["run", "fmt"]):
        dam, ok = g[g.damaged], g[~g.damaged]
        line = f"{run:52s} {fmt:5s} | {len(g):3d} answers, {len(dam):3d} damaged ({int(dam.deletion.sum())} deletions)"
        row = dict(run=run, fmt=fmt, answers=len(g), damaged=len(dam), deletions=int(dam.deletion.sum()), intact=len(ok))
        for rule in ("G1", "G3"):
            parts = {"all damage": dam[rule], "deletions": dam[dam.deletion][rule], "other damage": dam[~dam.deletion][rule],
                     "damage passing the tests": dam[dam.tests][rule], "false alarms on intact": ok[rule]}
            line += f"\n      {rule}: " + " ; ".join(f"{k} {int(v.sum())}/{len(v)}" for k, v in parts.items())
            row.update({f"{rule} {k}": f"{int(v.sum())}/{len(v)}" for k, v in parts.items()})
        print(line)
        out.append(row)
    pd.DataFrame(out).to_csv(ROOT + "/outputs/integrity_guard.csv", index=False)
