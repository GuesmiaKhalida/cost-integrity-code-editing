"""Offline tests of editfmt (no GPU, no network). Run: python tests/test_editfmt.py"""
import os
import random
import sys
import sysconfig
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import editfmt as E  # noqa: E402

FAILS = []


def check(cond, msg):
    """Record a failed check without stopping the tests."""
    if not cond:
        FAILS.append(msg)
        print("FAILED:", msg)


def norm(s):
    """Normalize the end of a file to a single newline."""
    return s.rstrip() + "\n"


# 1. The one-shot example is consistent between the two formats -----------------
blocks, err = E.parse_sr(E.ONE_SHOT_SR)
check(err is None and len(blocks) == 3 and blocks[2][0] == [], "sr example: 3 blocks, one of them an append")
code, aerr, lvl = E.apply_sr(E.ONE_SHOT["before"], blocks, "strict")
check(aerr is None and norm(code) == norm(E.ONE_SHOT["after"]), "sr example -> after (strict)")

# 2. Block parsing ---------------------------------------------------------------
src = "a = 1\nb = 2\nc = 3\n"
b, e = E.parse_sr("```\n<<<<<<< SEARCH\nb = 2\n=======\nb = 20\n>>>>>>> REPLACE\n```")
check(e is None and b == [(["b = 2"], ["b = 20"])], "block inside ``` fences")
b, e = E.parse_sr("<<<<<<< SEARCH\n=======\nd = 4\n>>>>>>> REPLACE")
code, aerr, _ = E.apply_sr(src, b)
check(code == "a = 1\nb = 2\nc = 3\nd = 4\n", "empty SEARCH = append at the end")
b, e = E.parse_sr("<<<<<<< SEARCH\nb = 2\n=======\n>>>>>>> REPLACE\n")
code, aerr, _ = E.apply_sr(src, b)
check(code == "a = 1\nc = 3\n", "empty REPLACE = deletion")
check(E.parse_sr("some text without blocks")[1] == "no_blocks", "no block")
check(E.parse_sr("<<<<<<< SEARCH\nb = 2\n=======\nb = 3\n")[1] == "malformed", "malformed block")
b, _ = E.parse_sr("<<<<<<< SEARCH\nb = 9\n=======\nb = 3\n>>>>>>> REPLACE")
check(E.apply_sr(src, b)[1][0] == "not_found", "not found")
b, _ = E.parse_sr("<<<<<<< SEARCH\nx\n=======\ny\n>>>>>>> REPLACE")
check(E.apply_sr("x\nz\nx\n", b)[1][0] == "not_unique", "not unique")

# 3. Lenient matching ------------------------------------------------------------
f = "def f(x):\n    if x:\n        return 1\n    return 0\n"
b, _ = E.parse_sr("<<<<<<< SEARCH\n    if x:   \n        return 1\n=======\n    if x > 0:\n        return 1\n>>>>>>> REPLACE")
check(E.apply_sr(f, b, "strict")[0] is None, "trailing spaces: rejected in strict mode")
code, aerr, lvl = E.apply_sr(f, b, "lenient")
check(aerr is None and lvl == "ws" and "if x > 0:" in code, "trailing spaces: accepted in lenient mode (ws)")
b, _ = E.parse_sr("<<<<<<< SEARCH\nif x:\n    return 1\n=======\nif x > 0:\n    return 2\n>>>>>>> REPLACE")
code, aerr, lvl = E.apply_sr(f, b, "lenient")
check(aerr is None and lvl == "indent" and "    if x > 0:\n        return 2\n" in code,
      "shifted indentation: re-indented (indent)")
v = E.verify("sr", f, "<<<<<<< SEARCH\nif x:\n    return 1\n=======\nif x > 0:\n    return 2\n>>>>>>> REPLACE", "stop")
check(v.ok and v.strict_ok is False and v.level == "indent", "verify: strict_ok false, level indent")
v = E.verify("sr", f, "<<<<<<< SEARCH\n    return 0\n=======\n    return (\n>>>>>>> REPLACE", "stop")
check(not v.ok and v.error == "syntax_error", "verify: syntax error after application")
v = E.verify("whole", f, "```python\ndef f(x):\n    return 2\n# Example usage:\nprint(f(1))\n```", "stop")
check(v.ok and "print" not in v.code, "whole: extraction and 'Example usage' normalization")
check(E.verify("whole", f, "```python\ndef f(:\n```", "stop").error == "syntax_error", "whole: syntax error")
check(E.verify("whole", f, "```python\ndef f(x):\n    ret", "length").error == "truncated", "truncated")

# 4. Reference blocks: fuzzing on standard-library files --------------------------
rng = random.Random(0)
stdlib = Path(sysconfig.get_paths()["stdlib"])
files = sorted(p for p in stdlib.glob("*.py") if 2_000 < p.stat().st_size < 60_000)
rng.shuffle(files)
n_cases = n_ok = 0
for path in files[:60]:
    a = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    if len(a) < 20:
        continue
    for _ in range(5):
        bl = list(a)
        for _ in range(rng.randint(1, 4)):
            op = rng.choice(["del", "ins", "mod", "dup"])
            i = rng.randrange(len(bl))
            if op == "del":
                del bl[i:i + rng.randint(1, 3)]
            elif op == "ins":
                bl[i:i] = [f"    x_{rng.randint(0, 999)} = {rng.randint(0, 9)}" for _ in range(rng.randint(1, 3))]
            elif op == "mod":
                bl[i] = bl[i] + "  # modified"
            else:  # duplicate an existing line to test uniqueness
                bl.insert(rng.randrange(len(bl)), bl[i])
        before, after = "\n".join(a) + "\n", "\n".join(bl) + "\n"
        g = E.gold_sr_blocks(before, after)
        res, aerr, _ = E.apply_sr(before, g, "strict")
        n_cases += 1
        n_ok += (aerr is None and res == E.from_lines(E.to_lines(after)))
check(n_cases > 200 and n_ok == n_cases, f"reference-block fuzzing: {n_ok}/{n_cases}")
print(f"reference-block fuzzing: {n_ok}/{n_cases} exact reconstructions")
for fmt_fn in (E.format_sr, E.format_sr_fenced):
    bb, ee = E.parse_sr(fmt_fn(E.gold_sr_blocks(E.ONE_SHOT["before"], E.ONE_SHOT["after"])))
    check(ee is None and norm(E.apply_sr(E.ONE_SHOT["before"], bb, "strict")[0]) == norm(E.ONE_SHOT["after"]),
          f"{fmt_fn.__name__} -> parse_sr round trip")
# a SEARCH section made of one blank line must not turn into an append
bb, _ = E.parse_sr(E.format_sr_fenced([([""], ["# blank"])]))
check(bb == [([""], ["# blank"])], "SEARCH with one blank line is kept")
b, _ = E.parse_sr(E.format_sr(E.gold_sr_blocks(E.ONE_SHOT["before"], E.ONE_SHOT["after"])))
check(norm(E.apply_sr(E.ONE_SHOT["before"], b, "strict")[0]) == norm(E.ONE_SHOT["after"]),
      "format_sr -> parse_sr round trip")

# 5. Full loop with a scripted backend ---------------------------------------------
TASKS = [
    {"full_name": "A_mean", "id": 1, "taxonomy": {"change_kind": "corrective"},
     "before": "def mean(xs):\n    return sum(xs) / len(xs)\n",
     "after": "def mean(xs):\n    if not xs:\n        return 0.0\n    return sum(xs) / len(xs)\n",
     "tests": "assert mean([]) == 0.0\nassert mean([1, 2, 3]) == 2\n",
     "instruction_descriptive": "Return 0.0 when the list is empty.", "instruction_lazy": "handle empty"},
    {"full_name": "B_stack", "id": 2, "taxonomy": {"change_kind": "perfective"},
     "before": "class Stack:\n    def __init__(self):\n        self.items = []\n\n    def push(self, x):\n        self.items.append(x)\n\n    def pop(self):\n        return self.items.pop()\n",
     "after": "class Stack:\n    def __init__(self):\n        self.items = []\n\n    def push(self, x):\n        self.items.append(x)\n\n    def pop(self):\n        return self.items.pop()\n\n    def peek(self):\n        return self.items[-1]\n",
     "tests": "s = Stack()\ns.push(3)\nassert s.peek() == 3\nassert s.pop() == 3\n",
     "instruction_descriptive": "Add a peek method returning the top item.", "instruction_lazy": "add peek"},
    {"full_name": "C_fact", "id": 3, "taxonomy": {"change_kind": "corrective"},
     "before": "def fact(n):\n    r = 1\n    for i in range(1, n):\n        r *= i\n    return r\n",
     "after": "def fact(n):\n    r = 1\n    for i in range(1, n + 1):\n        r *= i\n    return r\n",
     "tests": "assert fact(0) == 1\nassert fact(5) == 120\n",
     "instruction_descriptive": "Fix the off-by-one error.", "instruction_lazy": "fix"},
]
problems = E.canitedit_rows_to_problems(TASKS)
check(len(problems) == 6, "6 synthetic problems")
by_key = {E.user_message(p["before"], p["instruction"]): p for p in problems}


def scripted(messages):
    """Scripted answers covering retries, lenient matching and answers without blocks."""
    p = by_key[messages[3]["content"]]
    attempt = (len(messages) - 4) // 2
    fmt = "whole" if messages[0]["content"] == E.SYSTEM["whole"] else "sr"
    name = p["task_id"]
    if fmt == "whole":
        if name == "B_stack" and attempt == 0:
            return "```python\nclass Stack(:\n```"                       # syntax error -> retry
        return f"```python\n{p['after']}```"
    if name == "A_mean":
        if attempt == 0:
            return "<<<<<<< SEARCH\n    return sum(xs)/len(xs)\n=======\n    return 0\n>>>>>>> REPLACE"
        return ("<<<<<<< SEARCH\ndef mean(xs):\n=======\ndef mean(xs):\n    if not xs:\n        return 0.0\n"
                ">>>>>>> REPLACE")
    if name == "B_stack":                                                  # shifted indentation
        return ("<<<<<<< SEARCH\ndef pop(self):\n    return self.items.pop()\n=======\n"
                "def pop(self):\n    return self.items.pop()\n\ndef peek(self):\n    return self.items[-1]\n"
                ">>>>>>> REPLACE")
    return "Here is the fix: change range(1, n) to range(1, n + 1)."     # never any block


be = E.ScriptedBackend(scripted)
rows_w, meta_w = E.run_format(problems, "whole", be, max_retries=1, workers=2, log=lambda *a: None)
rows_s, meta_s = E.run_format(problems, "sr", be, max_retries=1, workers=2, log=lambda *a: None)
R = {(r["task_id"], r["style"], r["fmt"]): r for r in rows_w + rows_s}
check(all(R[(t, s, "whole")]["passed"] for t in ("A_mean", "B_stack", "C_fact") for s in ("descriptive", "lazy")),
      "whole: everything passes after retries")
check(R[("B_stack", "lazy", "whole")]["n_attempts"] == 2 and R[("B_stack", "lazy", "whole")]["first_error"] == "syntax_error",
      "whole B: retry after a syntax error")
ra = R[("A_mean", "descriptive", "sr")]
check(ra["n_attempts"] == 2 and ra["first_error"] == "not_found" and ra["passed"], "sr A: not found, then fixed")
check(ra["input_tokens"] == sum(a["input_tokens"] for a in ra["attempts"]) and ra["attempts"][1]["input_tokens"] > ra["attempts"][0]["input_tokens"],
      "sr A: input tokens summed, the retry sends the conversation again")
rb = R[("B_stack", "descriptive", "sr")]
check(rb["passed"] and rb["attempts"][0]["level"] == "indent" and rb["strict_ok_first"] is False,
      "sr B: accepted in lenient mode only")
rc = R[("C_fact", "descriptive", "sr")]
check(not rc["applied"] and rc["n_attempts"] == 2 and rc["test_status"] == "not_applied", "sr C: never applicable")

rows = rows_w + rows_s
feats = {p["pid"]: E.task_features(p, E._rough_count) for p in problems}
st = E.strategy_outcomes(rows, feats)
casc = st[(st.strategy == "cascade_sr_then_whole")].set_index("pid")
pc = "C_fact::descriptive"
check(bool(casc.loc[pc, "passed"]) and casc.loc[pc, "output_tokens"] == R[("C_fact", "descriptive", "sr")]["output_tokens"] + R[("C_fact", "descriptive", "whole")]["output_tokens"],
      "cascade: sr cost plus whole cost when sr fails")
orc = st[st.strategy == "oracle"]
check(orc.passed.all(), "oracle: succeeds when one of the formats succeeds")
print(E.summary_table(rows).T)
print(E.strategy_table(st, B=200))
print(E.paired_test(rows, B=200))
print(E.error_table(rows))
check(feats["A_mean::descriptive"]["gold_hunks"] == 1 and feats["A_mean::descriptive"]["gold_changed_lines"] == 2,
      "features: 1 block, 2 added lines")

# 6. End-to-end oracle: 100% expected ----------------------------------------------
ob = E.OracleBackend(problems)
for fmt in E.FORMATS:
    r, _ = E.run_format(problems, fmt, ob, workers=2, log=lambda *a: None)
    check(all(x["passed"] and x["strict_ok_first"] for x in r), f"oracle {fmt}: 100%")

print("\n" + ("ALL TESTS PASSED" if not FAILS else f"{len(FAILS)} FAILURE(S)"))
sys.exit(1 if FAILS else 0)
