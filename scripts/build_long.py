"""Build the long-file extension of CanItEdit.

Each target task is embedded in real Python code taken from the ``before`` programs of other CanItEdit
tasks, until the file reaches a target length in tokens. The requested edit, the instructions and the
tests are those of the target task.

The rules are fixed in advance and deterministic (one seed per task and level):

* Eligible piece: the ``before`` program of another non-excluded task that parses, imports only
  standard-library modules, contains at module level only imports, function and class definitions,
  assignments without calls and docstrings, and does not shadow any built-in name.
* No name collision: the names defined at module level by a piece must not appear in the target task
  (code before and after the edit, tests) nor in the other pieces selected for the same file.
* Pieces are drawn in a seeded random order and added until the file reaches the target length (at least
  one piece); half of the pieces go before the target code, the other half after it.
* The long reference solution is the target task's ``after`` program surrounded by the same pieces.
* Target tasks whose tests read the source of the whole module are excluded (38_high_order), since the
  surrounding code makes them fail by construction.

Usage: python build_long.py <canitedit.parquet> <features.csv> <output.jsonl> [levels]

``levels`` is a comma-separated list of target lengths in tokens (default: 1000,2000).

``features.csv`` is the feature table of a short-file run (``results/short/<model>/features.csv``), which gives the number
of tokens of each ``before`` program with the model tokenizer.
"""
from __future__ import annotations

import ast
import builtins
import hashlib
import json
import random
import sys

STD = set(sys.stdlib_module_names)
BUILTIN_NAMES = set(dir(builtins))
EXCLUDED = {"47_merge_sort", "55_bm25", "60_unique_number", "78_llm_inference"}
LEVELS = (1000, 2000)
SEP = "\n\n\n"


def top_level_names(tree: ast.Module) -> set[str]:
    """Names bound at module level (definitions, imports and assignment targets)."""
    names = set()
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(n.name)
        elif isinstance(n, ast.Import):
            names.update((a.asname or a.name).split(".")[0] for a in n.names)
        elif isinstance(n, ast.ImportFrom):
            names.update(a.asname or a.name for a in n.names)
        elif isinstance(n, (ast.Assign, ast.AnnAssign)):
            targets = n.targets if isinstance(n, ast.Assign) else [n.target]
            for t in targets:
                for x in ast.walk(t):
                    if isinstance(x, ast.Name):
                        names.add(x.id)
    return names


def all_identifiers(code: str) -> set[str]:
    """Every identifier used in ``code`` (names, attributes, definitions, imports); empty if it does not parse."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return set()
    ids = set()
    for x in ast.walk(tree):
        if isinstance(x, ast.Name):
            ids.add(x.id)
        elif isinstance(x, ast.Attribute):
            ids.add(x.attr)
        elif isinstance(x, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            ids.add(x.name)
        elif isinstance(x, ast.alias):
            ids.add((x.asname or x.name).split(".")[0])
    return ids


def eligible_piece(code: str):
    """Check whether a program can be used as surrounding code.

    Returns:
        ``(ok, reason, defined_names)``.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False, "syntax_error", set()
    for n in tree.body:
        if isinstance(n, ast.Import):
            if any(a.name.split(".")[0] not in STD for a in n.names):
                return False, "non_standard_import", set()
        elif isinstance(n, ast.ImportFrom):
            if (n.module or "").split(".")[0] not in STD or n.level:
                return False, "non_standard_import", set()
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            pass
        elif isinstance(n, (ast.Assign, ast.AnnAssign)):
            if n.value is not None and any(isinstance(x, ast.Call) for x in ast.walk(n.value)):
                return False, "assignment_with_call", set()
        elif isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str):
            pass
        else:
            return False, "module_level_statement", set()
    names = top_level_names(tree)
    if names & BUILTIN_NAMES:
        return False, "shadows_builtin", set()
    return True, "ok", names


def reads_module_source(tests: str) -> bool:
    """True if the tests read the source of the whole module, which surrounding code would break."""
    t = tests.replace(" ", "")
    return "getsource(sys.modules" in t or "open(__file__" in t


def seed_for(task: str, level: int) -> int:
    """Deterministic seed of a (task, level) pair."""
    return int(hashlib.sha256(f"{task}|{level}".encode()).hexdigest()[:8], 16)


def build(rows, tokens_by_task, levels=LEVELS):
    """Build the long-file records.

    Args:
        rows: CanItEdit rows.
        tokens_by_task: Number of tokens of each task's ``before`` program.
        levels: Target lengths in tokens.

    Returns:
        ``(records, reasons)``: one record per (target task, level), and the eligibility reason of each task.
    """
    pieces = {}
    reasons = {}
    for r in rows:
        if r["full_name"] in EXCLUDED:
            continue
        ok, why, names = eligible_piece(r["before"])
        reasons[r["full_name"]] = why
        if ok:
            pieces[r["full_name"]] = {"code": r["before"].strip("\n"), "names": names,
                                      "tokens": int(tokens_by_task[r["full_name"]])}
    out = []
    for r in rows:
        t = r["full_name"]
        if t in EXCLUDED:
            continue
        if reads_module_source(r["tests"]):   # e.g. 38_high_order, whose tests search the whole module source
            continue
        forbidden =(all_identifiers(r["before"]) | all_identifiers(r["after"]) | all_identifiers(r["tests"]))
        base_tok = int(tokens_by_task[t])
        for level in levels:
            rng = random.Random(seed_for(t, level))
            cand = sorted(k for k in pieces if k != t)
            rng.shuffle(cand)
            chosen, used, total = [], set(), base_tok
            for k in cand:
                if total >= level and chosen:
                    break
                p = pieces[k]
                if p["names"] & forbidden or p["names"] & used:
                    continue
                chosen.append(k)
                used |= p["names"]
                total += p["tokens"] + 2
            half = len(chosen) // 2
            pre, post = chosen[:half], chosen[half:]
            pre_code = [pieces[k]["code"] for k in pre]
            post_code = [pieces[k]["code"] for k in post]
            before_long = SEP.join(pre_code + [r["before"].strip("\n")] + post_code) + "\n"
            after_long = SEP.join(pre_code + [r["after"].strip("\n")] + post_code) + "\n"
            out.append({
                "id": int(r["id"]), "full_name": f"{t}@L{level}", "task_id": t, "level": level,
                "before": before_long, "after": after_long, "tests": r["tests"],
                "instruction_descriptive": r["instruction_descriptive"],
                "instruction_lazy": r["instruction_lazy"],
                "taxonomy": {k: v for k, v in (r.get("taxonomy") or {}).items()},
                "padding": pre_code + post_code, "padding_tasks": pre + post, "pieces_before_target": len(pre),
                "target_tokens": base_tok, "before_tokens_est": total,
            })
    return out, reasons


def main():
    """Command-line entry point (see the module docstring)."""
    import pandas as pd
    pq, feats, dst = sys.argv[1], sys.argv[2], sys.argv[3]
    levels = tuple(int(x) for x in sys.argv[4].split(",")) if len(sys.argv) > 4 else LEVELS
    rows = pd.read_parquet(pq).to_dict("records")
    for r in rows:
        if r.get("taxonomy") is not None and not isinstance(r["taxonomy"], dict):
            r["taxonomy"] = dict(r["taxonomy"])
    F = pd.read_csv(feats)
    F["task"] = F.pid.str.split("::").str[0]
    tok = F.groupby("task").before_tokens.first().to_dict()
    recs, reasons = build(rows, tok, levels)
    with open(dst, "w", encoding="utf-8") as f:
        for x in recs:
            f.write(json.dumps(x, ensure_ascii=False, default=str) + "\n")
    import collections
    print("eligible pieces:", sum(v == "ok" for v in reasons.values()), dict(collections.Counter(reasons.values())))
    print("records:", len(recs))


if __name__ == "__main__":
    main()
