"""Real-file check on Aider's refactoring benchmark: data loading, refactoring check and integrity check.

* ``load_refactor`` turns ``aider_refactor.jsonl`` into problems in the format used by ``editfmt``.
* ``check_refactor`` is the benchmark's check, re-implemented from Aider's ``benchmark/refactor_tools.py``
  (Apache License 2.0): the file parses, the method exists as a top-level function whose number of AST nodes is
  within 10% of the original method, and the class is smaller by about the size of the method (within 10%).
  The check does not run the code.
* ``surrounding_intact`` and ``lost_lines`` implement the integrity check: every non-blank line of the original
  file outside the method (decorators included) and not containing the method's name must remain in the answer,
  as many times as in the original, ignoring whitespace.
* ``run_format_static`` runs ``editfmt.run_format`` without executing the programs (the source files import
  their original projects, which are not installed); ``add_checks`` then sets the success fields.
"""
from __future__ import annotations

import ast
import collections
import json
import re

import editfmt as E

__version__ = "0.1"

DELETION_LINES = 10


def load_refactor(path: str) -> list[dict]:
    """Load the real-file problems (one per task, instruction of the benchmark)."""
    problems = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            problems.append({
                "pid": f"{r['task_id']}::refactor", "task_id": r["task_id"], "style": "refactor", "change_kind": "refactor",
                "instruction": r["instruction"], "before": r["before"], "after": r["after"], "tests": "",
                "method": r["method"], "method_children": r["method_children"],
                "class_name": r["class_name"], "class_children": r["class_children"],
            })
    return problems


def _with_parents(tree):
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            child.parent = node
    return tree


def check_refactor(code: str | None, p: dict) -> tuple[bool, str]:
    """Refactoring check of the benchmark. Returns (passed, reason of failure or "ok")."""
    if code is None:
        return False, "no final program"
    try:
        tree = _with_parents(ast.parse(code))
    except (SyntaxError, ValueError):
        return False, "does not parse"
    funcs = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == p["method"]]
    if not funcs:
        return False, "function not found"
    top = [n for n in funcs if isinstance(getattr(n, "parent", None), ast.Module)]
    if not top:
        return False, "not a top-level function"
    size = sum(1 for _ in ast.walk(top[0]))
    if abs(size - p["method_children"]) * 100 / p["method_children"] >= 10:
        return False, f"function has {size} AST nodes, method had {p['method_children']}"
    cls = next((n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == p["class_name"]), None)
    if cls is None:
        return False, "class not found"
    expected = p["class_children"] - p["method_children"]
    csize = sum(1 for _ in ast.walk(cls))
    if abs(csize - expected) * 100 / expected >= 10:
        return False, f"class has {csize} AST nodes, about {expected} expected"
    return True, "ok"


def _norm(code: str) -> list[str]:
    return [re.sub(r"\s+", "", l) for l in (code or "").replace("\r\n", "\n").split("\n") if l.strip()]


def surrounding_lines(p: dict) -> collections.Counter:
    """Whitespace-free lines of the original file that the refactoring must not touch."""
    before = p["before"]
    tree = ast.parse(before)
    cls = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == p["class_name"])
    node = next(b for b in cls.body if isinstance(b, (ast.FunctionDef, ast.AsyncFunctionDef)) and b.name == p["method"])
    start = min([d.lineno for d in node.decorator_list] + [node.lineno]) - 1
    lines = before.replace("\r\n", "\n").split("\n")
    name = re.compile(rf"\b{re.escape(p['method'])}\b")
    keep = [l for i, l in enumerate(lines) if not (start <= i < node.end_lineno) and not name.search(l)]
    return collections.Counter(_norm("\n".join(keep)))


def lost_lines(code: str | None, p: dict) -> int:
    """Number of lines that the refactoring must not touch and that are missing from ``code``."""
    need = surrounding_lines(p)
    got = collections.Counter(_norm(code or ""))
    return sum(max(0, k - got[l]) for l, k in need.items())


def surrounding_intact(code: str | None, p: dict) -> bool:
    """True if every line that the refactoring must not touch is still in ``code`` (a missing program is not intact)."""
    return code is not None and lost_lines(code, p) == 0


def run_format_static(problems, fmt: str, backend, **kwargs):
    """``editfmt.run_format`` with program execution disabled (the check is static)."""
    original = E.run_many
    E.run_many = lambda items, timeout=60.0, workers=None: [{"status": "not_run", "stderr_tail": "", "seconds": 0.0} for _ in items]
    try:
        return E.run_format(problems, fmt, backend, **kwargs)
    finally:
        E.run_many = original


def add_checks(rows: list[dict], problems: list[dict]) -> list[dict]:
    """Add the success fields to result rows (in place).

    ``passed_tests_only`` is the benchmark's refactoring check, ``intact`` the integrity check, ``passed_strict``
    both, ``lost_lines`` the number of untouched lines missing, and ``passed`` is set to ``passed_strict``.
    """
    by = {p["pid"]: p for p in problems}
    for r in rows:
        p = by[r["pid"]]
        ok, why = check_refactor(r.get("final_code"), p)
        r["passed_tests_only"], r["check_reason"] = ok, why
        r["lost_lines"] = lost_lines(r.get("final_code"), p) if r.get("final_code") is not None else None
        r["intact"] = surrounding_intact(r.get("final_code"), p)
        r["passed_strict"] = bool(ok and r["intact"])
        r["passed"] = r["passed_strict"]
        r["test_status"] = "pass" if ok else "fail"
    return rows
