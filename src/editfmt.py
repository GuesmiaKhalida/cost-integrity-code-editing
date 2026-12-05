"""Whole-file rewriting versus search/replace editing with open code LLMs on CanItEdit.

This module implements the evaluation protocol of the study:

* loading CanItEdit (105 tasks x 2 instruction styles = 210 problems);
* the frozen prompts of the two output formats, both following Aider's edit formats:
  ``whole`` (complete updated file) and ``sr`` (SEARCH/REPLACE blocks);
* parsing, verification and application of model outputs, with a strict and a lenient matcher;
* execution of the hidden tests in a separate process;
* generation backends: Hugging Face transformers with greedy decoding, and scripted and oracle
  backends used for local checks;
* the generation / verification / retry loop, which logs the raw output, the verifier verdict and
  the token counts of every attempt;
* offline analysis helpers (summary tables, strategy replay, paired tests, cluster bootstrap).

Because every attempt is logged, any selection strategy (always one format, cascade, length
threshold, oracle) can be recomputed from the logs without new generations.
"""
from __future__ import annotations

import ast
import difflib
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, asdict
from typing import Callable, Optional

FORMATS = ("whole", "sr")
__version__ = "0.3.0"   # protocol version used for all reported runs (prompts frozen)

# =========================================================================
# Data
# =========================================================================

def load_canitedit(revision: Optional[str] = None) -> list[dict]:
    """Load CanItEdit from the Hugging Face Hub.

    Args:
        revision: Dataset revision (commit) to load; ``None`` loads the latest one.

    Returns:
        The 210 problems (105 tasks x 2 instruction styles), see ``canitedit_rows_to_problems``.
    """
    import datasets
    ds = datasets.load_dataset("nuprl/CanItEdit", split="test", revision=revision)
    return canitedit_rows_to_problems(list(ds))


def canitedit_rows_to_problems(rows) -> list[dict]:
    """Turn CanItEdit rows into problems, one per (task, instruction style) pair."""
    problems = []
    for ex in rows:
        tax = ex.get("taxonomy") or {}
        for style in ("descriptive", "lazy"):
            problems.append({
                "pid": f"{ex['full_name']}::{style}",
                "task_id": ex["full_name"],        # grouping key (two problems per task)
                "style": style,
                "change_kind": tax.get("change_kind"),
                "instruction": ex[f"instruction_{style}"],
                "before": ex["before"],
                "after": ex["after"],
                "tests": ex["tests"],
            })
    return problems


def dataset_fingerprint(problems) -> str:
    """Short SHA-256 fingerprint of the problems (identifier, instruction, code and tests)."""
    h = hashlib.sha256()
    for p in sorted(problems, key=lambda p: p["pid"]):
        for k in ("pid", "instruction", "before", "after", "tests"):
            h.update(p[k].encode("utf-8"))
            h.update(b"\0")
    return h.hexdigest()[:16]

# =========================================================================
# Prompts (the same one-shot example for both formats)
# =========================================================================

ONE_SHOT = {
    "before": '''import math


def area_circle(r):
    return math.pi * r * r


def area_square(side):
    return side * side


def describe(shape, value):
    if shape == "circle":
        return f"Circle of area {area_circle(value):.2f}"
    if shape == "square":
        return f"Square of area {area_square(value):.2f}"
    return "Unknown shape"''',
    "instruction": ('Add a function area_triangle(base, height) that returns half of base times height, '
                    'make describe support the shape "triangle", where value is a tuple (base, height), '
                    'and add a function area_rectangle(width, height) at the end of the file.'),
    "after": '''import math


def area_circle(r):
    return math.pi * r * r


def area_square(side):
    return side * side


def area_triangle(base, height):
    return 0.5 * base * height


def describe(shape, value):
    if shape == "circle":
        return f"Circle of area {area_circle(value):.2f}"
    if shape == "square":
        return f"Square of area {area_square(value):.2f}"
    if shape == "triangle":
        return f"Triangle of area {area_triangle(*value):.2f}"
    return "Unknown shape"


def area_rectangle(width, height):
    return width * height''',
}

FILENAME = "program.py"

# Aider's SEARCH/REPLACE format (aider/coders/editblock_prompts.py, Apache License 2.0), adapted to a
# single file without prose or commands: the file name alone on a line, then the block in a ```python fence.
_SR_EXAMPLE_BLOCKS = [
    ("""def area_square(side):
    return side * side""",
     """def area_square(side):
    return side * side


def area_triangle(base, height):
    return 0.5 * base * height"""),
    ('''        return f"Square of area {area_square(value):.2f}"
    return "Unknown shape"''',
     '''        return f"Square of area {area_square(value):.2f}"
    if shape == "triangle":
        return f"Triangle of area {area_triangle(*value):.2f}"
    return "Unknown shape"'''),
    ("", """

def area_rectangle(width, height):
    return width * height"""),
]


def _fenced_sr_block(search: str, replace: str) -> str:
    """Format one block of the one-shot example in the fenced format requested from the model."""
    s = search + "\n" if search else ""
    r = replace + "\n" if replace else ""
    return f"{FILENAME}\n```python\n<<<<<<< SEARCH\n{s}=======\n{r}>>>>>>> REPLACE\n```"


ONE_SHOT_SR = "\n\n".join(_fenced_sr_block(a, b) for a, b in _SR_EXAMPLE_BLOCKS)
ONE_SHOT_WHOLE = f"{FILENAME}\n```python\n{ONE_SHOT['after']}\n```"

_SYSTEM_COMMON = (f"You are PythonEditGPT. You will be provided the original code of the file {FILENAME} and an "
                  "instruction that specifies the changes you need to make.")

SYSTEM = {
    "whole": _SYSTEM_COMMON + f""" Reply with the complete updated file, from the first line to the last, in this format:
1. The file name alone on a line: {FILENAME}
2. The opening fence and code language: ```python
3. The complete updated code
4. The closing fence: ```
Do not include any additional prose.""",
    "sr": _SYSTEM_COMMON + f""" Do not rewrite the whole file. Describe each change with a *SEARCH/REPLACE block*.

Every *SEARCH/REPLACE block* must use this format:
1. The file name alone on a line: {FILENAME}
2. The opening fence and code language: ```python
3. The start of search block: <<<<<<< SEARCH
4. A contiguous chunk of lines to search for in the existing source code
5. The dividing line: =======
6. The lines to replace into the source code
7. The end of the replace block: >>>>>>> REPLACE
8. The closing fence: ```

Every *SEARCH* section must *EXACTLY MATCH* the existing file content, character for character, including all comments, docstrings, etc.
Each *SEARCH* section must match only one place in the file: include enough lines to make it unique.
Keep *SEARCH/REPLACE* blocks concise. Include just the changing lines, and a few surrounding lines if needed for uniqueness. Do not include long runs of unchanging lines.
To delete code, leave the REPLACE section empty. To add code at the very end of the file, leave the SEARCH section empty.
Blocks are applied one after the other, in order.
Do not include any additional prose. ONLY EVER RETURN CODE IN A *SEARCH/REPLACE BLOCK*!""",
}


def user_message(before: str, instruction: str) -> str:
    """User turn: the current file in a fenced block, followed by the edit instruction."""
    return (f"## Code Before\n{FILENAME}\n```python\n{before.rstrip()}\n```\n\n"
            f"## Instruction\n{instruction.strip()}")


def build_messages(fmt: str, before: str, instruction: str) -> list[dict]:
    """Chat messages of a first attempt: system prompt, one-shot example, then the task.

    Args:
        fmt: Output format, ``"whole"`` or ``"sr"``.
        before: Current content of the file.
        instruction: Edit instruction.

    Returns:
        A list of chat messages (``role``, ``content``).
    """
    example_answer = ONE_SHOT_WHOLE if fmt == "whole" else ONE_SHOT_SR
    return [
        {"role": "system", "content": SYSTEM[fmt]},
        {"role": "user", "content": user_message(ONE_SHOT["before"], ONE_SHOT["instruction"])},
        {"role": "assistant", "content": example_answer},
        {"role": "user", "content": user_message(before, instruction)},
    ]

# =========================================================================
# Extraction, block parsing and application
# =========================================================================

_FENCE_RE = re.compile(r"```[^\n`]*\n(.*?)(?:```|\Z)", re.S)
_SR_BLOCK_RE = re.compile(
    r"^[ \t]*<{5,9}[ \t]*SEARCH[^\n]*\n(.*?)^[ \t]*={5,9}[ \t]*\n(.*?)^[ \t]*>{5,9}[ \t]*REPLACE[^\n]*(?:\n|\Z)",
    re.S | re.M)
_SR_OPEN_RE = re.compile(r"^[ \t]*<{5,9}[ \t]*SEARCH", re.M)


def extract_code(text: str) -> str:
    """Return the content of the first fenced code block of the answer, or the raw answer if there is none."""
    m = _FENCE_RE.search(text)
    return m.group(1) if m else text


def strip_example_usage(code: str) -> str:
    """Drop everything after ``# Example usage:``, as in the original CanItEdit evaluation (both formats)."""
    return code.split("# Example usage:")[0] if "# Example usage:" in code else code


def _lines(group: str) -> list[str]:
    """Split the text captured for a SEARCH or REPLACE section into lines."""
    if group == "":
        return []
    if group.endswith("\n"):
        group = group[:-1]
    return group.split("\n")


def to_lines(text: str) -> list[str]:
    """Split a file into lines (CRLF normalized, trailing newlines ignored)."""
    text = text.replace("\r\n", "\n").rstrip("\n")
    return text.split("\n") if text else []


def from_lines(lines: list[str]) -> str:
    """Join lines into a file that ends with a newline (empty string for no lines)."""
    return "\n".join(lines) + "\n" if lines else ""


def parse_sr(text: str):
    """Parse the SEARCH/REPLACE blocks of an answer.

    Returns:
        ``(blocks, None)`` where each block is ``(search_lines, replace_lines)``, or
        ``(None, error)`` with ``error`` in ``{"no_blocks", "malformed"}``.
    """
    blocks = [(_lines(m.group(1)), _lines(m.group(2))) for m in _SR_BLOCK_RE.finditer(text)]
    n_open = len(_SR_OPEN_RE.findall(text))
    if n_open == 0:
        return None, "no_blocks"
    if n_open != len(blocks):
        return None, "malformed"
    return blocks, None


def format_sr(blocks) -> str:
    """Format blocks as bare SEARCH/REPLACE text (without file name or fences)."""
    out = []
    for s, r in blocks:
        out.append("<<<<<<< SEARCH\n" + "".join(l + "\n" for l in s) + "=======\n"
                   + "".join(l + "\n" for l in r) + ">>>>>>> REPLACE\n")
    return "".join(out)


def format_sr_fenced(blocks) -> str:
    """Format blocks in Aider's fenced format (file name and fences), the format requested from the model."""
    return "\n\n".join(f"{FILENAME}\n```python\n<<<<<<< SEARCH\n" + "".join(l + "\n" for l in s)
                       + "=======\n" + "".join(l + "\n" for l in r) + ">>>>>>> REPLACE\n```"
                       for s, r in blocks)


def format_whole(code: str) -> str:
    """Format a complete file in the whole-file answer format."""
    return f"{FILENAME}\n```python\n{code.rstrip()}\n```"


def _indent(s: str) -> str:
    """Leading whitespace of a line."""
    return s[: len(s) - len(s.lstrip())]


def _windows(cur, pat, key):
    """Start indices of the windows of ``cur`` that match ``pat`` line by line under ``key``."""
    n = len(pat)
    kp = [key(x) for x in pat]
    return [i for i in range(len(cur) - n + 1) if [key(x) for x in cur[i:i + n]] == kp]


def _trim_blank_edges(s, r):
    """Remove blank lines at both ends of SEARCH, and as many blank lines at the ends of REPLACE."""
    s, r = list(s), list(r)
    while s and s[0].strip() == "":
        s.pop(0)
        if r and r[0].strip() == "":
            r.pop(0)
    while s and s[-1].strip() == "":
        s.pop()
        if r and r[-1].strip() == "":
            r.pop()
    return s, r


def _reindent(r_lines, s_first, f_first):
    """Shift the indentation of REPLACE by the difference between the file and SEARCH."""
    si, fi = _indent(s_first), _indent(f_first)
    if fi.startswith(si):
        add = fi[len(si):]
        return [add + l if l.strip() else l for l in r_lines]
    if si.startswith(fi):
        rem = si[len(fi):]
        return [l[len(rem):] if l.startswith(rem) else l for l in r_lines]
    return None


LEVELS = ("exact", "ws", "indent")


def apply_sr(before: str, blocks, mode: str = "lenient"):
    """Apply SEARCH/REPLACE blocks one after the other.

    Args:
        before: Current content of the file.
        blocks: List of ``(search_lines, replace_lines)``; an empty SEARCH appends to the end of the file.
        mode: ``"strict"`` accepts exact line-by-line matches only. ``"lenient"`` also tries a match that
            ignores trailing whitespace and blank lines at the block edges (``"ws"``), then a match that
            ignores leading indentation and re-indents the replacement (``"indent"``).

    Returns:
        ``(code, None, level)`` on success, where ``level`` is the most lenient level used, or
        ``(None, (error, block_index, info), None)`` with ``error`` in ``{"not_found", "not_unique"}``.
    """
    allowed = ("exact",) if mode == "strict" else LEVELS
    cur = to_lines(before)
    worst = "exact"
    for bi, (s, r) in enumerate(blocks):
        if not s:                     # empty SEARCH: append to the end of the file
            cur = cur + list(r)
            continue
        done = False
        for level in allowed:
            if level == "exact":
                cands = [(s, r)]
                key = lambda x: x
            elif level == "ws":
                cands = [(s, r), _trim_blank_edges(s, r)]
                key = lambda x: x.rstrip()
            else:
                cands = [_trim_blank_edges(s, r)]
                key = lambda x: x.strip()
            for ss, rr in cands:
                if not ss:
                    continue
                hits = _windows(cur, ss, key)
                if len(hits) > 1:
                    return None, ("not_unique", bi, len(hits)), None
                if len(hits) == 1:
                    i = hits[0]
                    if level == "indent":
                        fl = next(cur[i + k] for k, x in enumerate(ss) if x.strip())
                        sl = next(x for x in ss if x.strip())
                        rr = _reindent(rr, sl, fl)
                        if rr is None:
                            continue
                    cur = cur[:i] + list(rr) + cur[i + len(ss):]
                    if LEVELS.index(level) > LEVELS.index(worst):
                        worst = level
                    done = True
                    break
            if done:
                break
        if not done:
            return None, ("not_found", bi, "\n".join(s[:12])), None
    return from_lines(cur), None, worst


@dataclass
class Verdict:
    """Result of the verifier for one answer."""
    ok: bool
    code: Optional[str] = None
    error: Optional[str] = None     # no_blocks, malformed, not_found, not_unique, syntax_error, truncated, empty
    detail: str = ""                # message sent back to the model when it gets a retry
    level: Optional[str] = None     # matching level for sr (exact / ws / indent); None for whole
    strict_ok: Optional[bool] = None
    n_blocks: int = 0


def syntax_error(code: str) -> Optional[str]:
    """Return a short description of the first syntax error of ``code``, or ``None`` if it parses."""
    try:
        ast.parse(code)
        return None
    except SyntaxError as e:
        return f"line {e.lineno}: {e.msg}"
    except ValueError as e:
        return str(e)


def verify(fmt: str, before: str, raw: str, finish: str, apply_mode: str = "lenient") -> Verdict:
    """Check an answer before application; no test is run here.

    Args:
        fmt: Output format, ``"whole"`` or ``"sr"``.
        before: Current content of the file.
        raw: Raw model answer.
        finish: ``"stop"`` or ``"length"`` (output truncated at the token limit).
        apply_mode: Matching mode passed to ``apply_sr``.

    Returns:
        A ``Verdict``; when ``ok`` is true, ``code`` holds the edited program.
    """
    if finish == "length":
        return Verdict(False, error="truncated",
                       detail="your answer was cut off because it reached the length limit.")
    if fmt == "whole":
        code = extract_code(raw)
        if not code.strip():
            return Verdict(False, error="empty", detail="your answer contains no code.")
        code = strip_example_usage(code)
        se = syntax_error(code)
        if se:
            return Verdict(False, error="syntax_error", detail=f"the code has a syntax error at {se}.")
        return Verdict(True, code=code)

    blocks, perr = parse_sr(raw)
    if perr == "no_blocks":
        return Verdict(False, error=perr, detail="no SEARCH/REPLACE block was found in your answer.")
    if perr == "malformed":
        return Verdict(False, error=perr,
                       detail="a block is malformed; each block needs the three marker lines "
                              "<<<<<<< SEARCH, ======= and >>>>>>> REPLACE.")
    strict_code, _, _ = apply_sr(before, blocks, "strict")
    code, aerr, level = apply_sr(before, blocks, apply_mode)
    if aerr:
        kind, bi, info = aerr
        if kind == "not_found":
            detail = (f"the SEARCH part of block {bi + 1} does not match the original code:\n"
                      f"```\n{info}\n```")
        else:
            detail = (f"the SEARCH part of block {bi + 1} matches {info} places in the code; "
                      "add surrounding lines to make it unique.")
        return Verdict(False, error=kind, detail=detail, strict_ok=False, n_blocks=len(blocks))
    code = strip_example_usage(code)
    se = syntax_error(code)
    if se:
        return Verdict(False, error="syntax_error",
                       detail=f"after applying your blocks, the code has a syntax error at {se}.",
                       level=level, strict_ok=False, n_blocks=len(blocks))
    return Verdict(True, code=code, level=level, strict_ok=strict_code is not None, n_blocks=len(blocks))


def feedback(fmt: str, v: Verdict) -> str:
    """User message of a retry: the verifier's error and a reminder of the expected format."""
    if fmt == "sr":
        return (f"Your SEARCH/REPLACE blocks could not be applied: {v.detail}\n"
                "Answer again with corrected SEARCH/REPLACE blocks for the original code given above. "
                "Each SEARCH part must copy lines from that code exactly.")
    return (f"Your answer could not be used: {v.detail}\n"
            "Answer again with the complete updated code in a single ```python code block.")

# =========================================================================
# Reference edits (used by the checks and the task features)
# =========================================================================

def gold_sr_blocks(before: str, after: str):
    """Minimal SEARCH/REPLACE blocks that turn ``before`` into ``after``.

    Context lines are added around a changed region only when needed to make its SEARCH part unique.
    """
    a, b = to_lines(before), to_lines(after)
    cur = list(a)
    delta = 0
    blocks = []
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        s0, e0 = i1 + delta, i2 + delta
        cb = ca = 0
        while True:
            s, e = max(0, s0 - cb), min(len(cur), e0 + ca)
            search = cur[s:e]
            if search and len(_windows(cur, search, lambda x: x)) == 1:
                break
            if s == 0 and e == len(cur):
                break
            if (cb <= ca and s > 0) or e == len(cur):
                cb += 1
            else:
                ca += 1
        replace = cur[s:s0] + b[j1:j2] + cur[e0:e]
        if not search:                       # empty file
            blocks.append(([], replace))
            cur = cur + replace
        else:
            blocks.append((search, replace))
            cur = cur[:s] + replace + cur[e:]
        delta += (j2 - j1) - (i2 - i1)
    return blocks


def task_features(p: dict, count_tokens: Callable[[str], int]) -> dict:
    """Features of one problem.

    ``before_*``, ``instr_*``, ``n_defs``, ``instr_named_defs`` and ``style`` are known before generation and
    may be used by a selection rule. ``gold_*`` features are derived from the reference solution; they are for
    analysis only and must not be used by a selection rule.
    """
    before, after, instr = p["before"], p["after"], p["instruction"]
    bl = to_lines(before)
    gold = gold_sr_blocks(before, after)
    diff = [l for l in difflib.unified_diff(bl, to_lines(after), lineterm="", n=0)
            if l[:1] in "+-" and not l.startswith(("+++", "---"))]
    defs = set()
    try:
        for node in ast.walk(ast.parse(before)):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                defs.add(node.name)
    except (SyntaxError, ValueError):
        pass
    words = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", instr))
    gold_sr_tok = count_tokens(format_sr_fenced(gold))      # minimal outputs, in the requested format
    gold_whole_tok = count_tokens(format_whole(after))
    return {
        "pid": p["pid"],
        "before_lines": len(bl),
        "before_tokens": count_tokens(before),
        "instr_tokens": count_tokens(instr),
        "n_defs": len(defs),
        "instr_named_defs": len(defs & words),
        "gold_changed_lines": len(diff),
        "gold_hunks": len(gold),
        "gold_frac_changed": len(diff) / max(1, len(bl)),
        "gold_sr_tokens": gold_sr_tok,
        "gold_whole_tokens": gold_whole_tok,
        "gold_sr_shorter": gold_sr_tok < gold_whole_tok,
    }

# =========================================================================
# Hidden test execution
# =========================================================================

def run_program(code: str, tests: str, timeout: float = 60.0) -> dict:
    """Run a program followed by its tests in a fresh Python process.

    Returns:
        ``{"status": "pass" | "fail" | "timeout", "stderr_tail": str, "seconds": float}``; the program
        passes when the process exits with code 0 within ``timeout`` seconds.
    """
    program = code.rstrip() + "\n\n" + tests
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "program.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write(program)
        env = {**os.environ, "PYTHONHASHSEED": "0", "MPLBACKEND": "Agg", "CUDA_VISIBLE_DEVICES": ""}
        t0 = time.time()
        try:
            proc = subprocess.run([sys.executable, path], cwd=d, stdin=subprocess.DEVNULL,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                  timeout=timeout, env=env)
            status = "pass" if proc.returncode == 0 else "fail"
            err = proc.stderr.decode("utf-8", "replace")[-1500:]
        except subprocess.TimeoutExpired:
            status, err = "timeout", ""
    return {"status": status, "stderr_tail": err, "seconds": round(time.time() - t0, 2)}


def run_many(items, timeout: float = 60.0, workers: Optional[int] = None) -> list[dict]:
    """Run ``[(code, tests), ...]`` in parallel, one process per program; results keep the input order."""
    workers = workers or max(1, (os.cpu_count() or 2))
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(lambda it: run_program(it[0], it[1], timeout), items))


_TIMING_RE = re.compile(r"\b(?:time\.time|time\.perf_counter|perf_counter|time\.process_time|"
                        r"time\.monotonic|timeit)\b")


def timing_dependent(tests: str) -> bool:
    """True if the tests measure execution time (their outcome then depends on machine load)."""
    return bool(_TIMING_RE.search(tests))


def exclusions(tasks: dict, runs: int = 3, timeout: float = 60.0, log: Callable = print) -> dict:
    """Tasks excluded from both formats, with the reason.

    The rule is fixed in advance: a task is excluded if (1) its tests measure execution time, or (2) its
    reference solution fails at least once in ``runs`` executions in the current environment.

    Returns:
        A dictionary ``{task_id: reason}`` sorted by task identifier.
    """
    reasons = {t: "timing-dependent tests (outcome depends on machine load)"
               for t, p in tasks.items() if timing_dependent(p["tests"])}
    for k in range(runs):
        res = dict(zip(tasks, run_many([(p["after"], p["tests"]) for p in tasks.values()], timeout)))
        for t, r in res.items():
            if r["status"] != "pass" and t not in reasons:
                last = (r["stderr_tail"].strip().splitlines() or [r["status"]])[-1][:200]
                reasons[t] = f"reference solution failed ({r['status']}, run {k + 1}/{runs}): {last}"
        log(f"   reference run {k + 1}/{runs} finished")
    return dict(sorted(reasons.items()))

# =========================================================================
# Generation backends
# =========================================================================

class HFBackend:
    """Hugging Face transformers backend with greedy decoding and no repetition penalty.

    The sampling settings shipped with the model are overridden. Prompts are sorted by length and
    generated in left-padded batches of ``batch_size``.

    Args:
        model_id: Hugging Face model identifier.
        batch_size: Number of prompts generated together.
        device_map: Placement passed to ``from_pretrained`` (``"auto"`` splits the model over the GPUs).
        dtype: Weight dtype, ``"float16"`` by default.
        load_4bit: Load the weights in 4-bit NF4 (bitsandbytes).
        revision: Model revision (commit); recorded in ``settings``.
    """

    def __init__(self, model_id: str, batch_size: int = 8, device_map="auto",
                 dtype: str = "float16", load_4bit: bool = False, revision: Optional[str] = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.model_id, self.batch_size = model_id, batch_size
        self.tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        import transformers
        major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
        dtype_key = "dtype" if (major, minor) >= (4, 56) else "torch_dtype"
        kw = {"device_map": device_map, dtype_key: getattr(torch, dtype), "revision": revision}
        if load_4bit:
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, **kw).eval()
        dm = getattr(self.model, "hf_device_map", None) or {}
        off = sorted({str(v) for v in dm.values() if str(v) in ("cpu", "disk", "meta")})
        if off:
            raise RuntimeError(
                f"Part of the model is placed on {', '.join(off)} instead of the GPUs: GPU memory is "
                "insufficient, often because another model is already loaded in this session. Restart the "
                "session (Run > Restart session) and run everything again; otherwise use LOAD_4BIT = True or "
                "a smaller model.")
        eos = self.model.generation_config.eos_token_id
        eos = [eos] if isinstance(eos, int) else list(eos or [])
        if self.tok.eos_token_id is not None:
            eos.append(self.tok.eos_token_id)
        self.eos_ids = sorted(set(eos))
        # Greedy decoding without repetition penalty: override the sampling configuration shipped
        # with the model (Qwen2.5-Coder sets repetition_penalty to 1.05-1.1).
        g = self.model.generation_config
        g.do_sample, g.temperature, g.top_p, g.top_k, g.repetition_penalty = False, 1.0, 1.0, 50, 1.0
        g.eos_token_id, g.pad_token_id = self.eos_ids, self.tok.pad_token_id
        rev = revision or getattr(self.model.config, "_commit_hash", None)
        if rev is None:
            try:
                from huggingface_hub import model_info
                rev = model_info(model_id).sha
            except Exception:
                pass
        gpu_mem = {}
        if torch.cuda.is_available():
            gpu_mem = {f"cuda:{i}": round(torch.cuda.memory_allocated(i) / 2**30, 2)
                       for i in range(torch.cuda.device_count())}
        self.settings = {
            "model_id": model_id,
            "model_revision": rev,
            "gpu_memory_gib_after_load": gpu_mem,
            "dtype": dtype, "load_4bit": load_4bit, "device_map": str(device_map),
            "batch_size": batch_size, "decoding": "greedy", "repetition_penalty": 1.0,
            "eos_ids": self.eos_ids,
            "chat_template_sha": hashlib.sha256((self.tok.chat_template or "").encode()).hexdigest()[:12],
        }

    def render(self, messages) -> str:
        """Render chat messages with the model's chat template, ready for generation."""
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def count_tokens(self, text: str) -> int:
        """Number of tokens of ``text`` (no special tokens added)."""
        return len(self.tok(text, add_special_tokens=False)["input_ids"])

    def count_input_tokens(self, messages) -> int:
        """Number of input tokens of a rendered conversation."""
        return self.count_tokens(self.render(messages))

    def _gen_batch(self, texts, max_new_tokens):
        """Generate one batch; output tokens count the end-of-sequence token when generation stops."""
        torch = self.torch
        enc = self.tok(texts, return_tensors="pt", padding=True, add_special_tokens=False)
        enc = {k: v.to(self.model.device) for k, v in enc.items()}
        with torch.inference_mode():
            out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                      repetition_penalty=1.0, eos_token_id=self.eos_ids,
                                      pad_token_id=self.tok.pad_token_id)
        gen = out[:, enc["input_ids"].shape[1]:].tolist()
        res = []
        for ids in gen:
            n, finish = len(ids), "length"
            for k, t in enumerate(ids):
                if t in self.eos_ids:
                    n, finish = k, "stop"
                    break
            res.append({"text": self.tok.decode(ids[:n], skip_special_tokens=True),
                        "output_tokens": n + (1 if finish == "stop" else 0), "finish": finish})
        return res

    def _gen_safe(self, texts, max_new_tokens):
        """Generate a batch; on GPU out-of-memory, split it in two halves."""
        try:
            return self._gen_batch(texts, max_new_tokens)
        except self.torch.cuda.OutOfMemoryError:
            self.torch.cuda.empty_cache()
            if len(texts) == 1:
                raise
            h = len(texts) // 2
            return self._gen_safe(texts[:h], max_new_tokens) + self._gen_safe(texts[h:], max_new_tokens)

    def generate(self, convs, max_new_tokens: int):
        """Generate one answer per conversation.

        Returns:
            One ``{"text", "output_tokens", "finish"}`` dictionary per conversation, in input order.
        """
        texts = [self.render(m) for m in convs]
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        out = [None] * len(texts)
        for b0 in range(0, len(order), self.batch_size):
            idx = order[b0:b0 + self.batch_size]
            for i, r in zip(idx, self._gen_safe([texts[i] for i in idx], max_new_tokens)):
                out[i] = r
            print(f"  batch {b0 // self.batch_size + 1}/{(len(order) + self.batch_size - 1) // self.batch_size}",
                  end="\r", flush=True)
        print()
        return out


def _rough_count(text: str) -> int:
    """Approximate token count (words and punctuation), used by the offline backends."""
    return len(re.findall(r"\w+|[^\w\s]", text))


class ScriptedBackend:
    """Offline backend for local checks: ``fn(messages) -> text``."""

    def __init__(self, fn, count_tokens: Callable[[str], int] = _rough_count):
        self.fn, self.count_tokens = fn, count_tokens
        self.settings = {"model_id": "scripted"}

    def count_input_tokens(self, messages) -> int:
        """Approximate number of input tokens of a conversation."""
        return sum(self.count_tokens(m["content"]) + 4 for m in messages)

    def generate(self, convs, max_new_tokens: int):
        """Answer each conversation with ``fn``; outputs longer than ``max_new_tokens`` count as truncated."""
        res = []
        for m in convs:
            text = self.fn(m)
            n = self.count_tokens(text)
            finish = "length" if n > max_new_tokens else "stop"
            res.append({"text": text, "output_tokens": min(n, max_new_tokens) + (finish == "stop"),
                        "finish": finish})
        return res


class OracleBackend(ScriptedBackend):
    """Backend that answers the reference solution: end-to-end check of the pipeline (pass@1 must be 1.0)."""

    def __init__(self, problems, count_tokens: Callable[[str], int] = _rough_count):
        self.by_key = {user_message(p["before"], p["instruction"]): p for p in problems}

        def fn(messages):
            p = self.by_key[messages[3]["content"]]
            if messages[0]["content"] == SYSTEM["whole"]:
                return format_whole(p["after"])
            return format_sr_fenced(gold_sr_blocks(p["before"], p["after"]))

        super().__init__(fn, count_tokens)
        self.settings = {"model_id": "oracle"}

# =========================================================================
# Main loop
# =========================================================================

def run_format(problems, fmt: str, backend, *, max_retries: int = 1, max_new_tokens: int = 2048,
               apply_mode: str = "lenient", test_timeout: float = 60.0, workers: Optional[int] = None,
               log: Callable = print) -> tuple[list[dict], dict]:
    """Generate, verify, retry when needed, then run the hidden tests.

    A failed verification triggers at most ``max_retries`` retries; a retry sends the whole conversation
    again, followed by the verifier's message (``feedback``), and its input tokens are counted in full.

    Args:
        problems: Problems to solve (see ``canitedit_rows_to_problems``).
        fmt: Output format, ``"whole"`` or ``"sr"``.
        backend: Object with ``generate(convs, max_new_tokens)`` and ``count_input_tokens(messages)``.
        max_retries: Maximum number of retries after an answer that cannot be applied.
        max_new_tokens: Output limit per attempt; a truncated output fails verification.
        apply_mode: Matching mode for SEARCH/REPLACE blocks (see ``apply_sr``).
        test_timeout: Time limit of a test run, in seconds.
        workers: Number of parallel test processes (default: number of CPUs).
        log: Logging function.

    Returns:
        ``(rows, meta)``: one row per problem with all attempts, and run metadata (rounds, timings).
    """
    assert fmt in FORMATS
    states = [{"p": p, "messages": build_messages(fmt, p["before"], p["instruction"]),
               "attempts": [], "code": None} for p in problems]
    active = list(range(len(states)))
    rounds = []
    for attempt in range(max_retries + 1):
        if not active:
            break
        t0 = time.time()
        outs = backend.generate([states[i]["messages"] for i in active], max_new_tokens=max_new_tokens)
        dt = time.time() - t0
        nxt = []
        for i, out in zip(active, outs):
            st = states[i]
            n_in = backend.count_input_tokens(st["messages"])
            v = verify(fmt, st["p"]["before"], out["text"], out["finish"], apply_mode)
            prev = st["attempts"][-1] if st["attempts"] else None
            st["attempts"].append({
                "attempt": attempt, "input_tokens": n_in, "output_tokens": out["output_tokens"],
                "prefix_tokens_approx": (prev["input_tokens"] + prev["output_tokens"]) if prev else 0,
                "finish": out["finish"], "ok": v.ok, "error": v.error, "detail": v.detail,
                "level": v.level, "strict_ok": v.strict_ok, "n_blocks": v.n_blocks, "raw": out["text"],
            })
            if v.ok:
                st["code"] = v.code
            elif attempt < max_retries:
                st["messages"] = st["messages"] + [{"role": "assistant", "content": out["text"]},
                                                   {"role": "user", "content": feedback(fmt, v)}]
                nxt.append(i)
        n_ok = sum(1 for i in active if states[i]["attempts"][-1]["ok"])
        rounds.append({"attempt": attempt, "n": len(active), "n_ok": n_ok, "seconds": round(dt, 1),
                       "output_tokens": sum(o["output_tokens"] for o in outs)})
        log(f"[{fmt}] attempt {attempt}: {len(active)} generations in {dt:.0f} s, {n_ok} applicable")
        active = nxt

    t0 = time.time()
    todo = [i for i, st in enumerate(states) if st["code"] is not None]
    test_res = dict(zip(todo, run_many([(states[i]["code"], states[i]["p"]["tests"]) for i in todo],
                                       test_timeout, workers)))
    log(f"[{fmt}] tests run in {time.time() - t0:.0f} s")

    rows = []
    for i, st in enumerate(states):
        p, at = st["p"], st["attempts"]
        tr = test_res.get(i, {"status": "not_applied", "stderr_tail": "", "seconds": 0})
        rows.append({
            "pid": p["pid"], "task_id": p["task_id"], "style": p["style"], "change_kind": p["change_kind"],
            "fmt": fmt, "n_attempts": len(at),
            "applied_first": at[0]["ok"], "strict_ok_first": bool(at[0]["strict_ok"]) if fmt == "sr" else at[0]["ok"],
            "applied": st["code"] is not None, "test_status": tr["status"], "passed": tr["status"] == "pass",
            "input_tokens": sum(a["input_tokens"] for a in at),
            "output_tokens": sum(a["output_tokens"] for a in at),
            "total_tokens": sum(a["input_tokens"] + a["output_tokens"] for a in at),
            "first_error": at[0]["error"], "final_error": at[-1]["error"],
            "attempts": at, "final_code": st["code"], "stderr_tail": tr["stderr_tail"],
            "test_seconds": tr["seconds"],
        })
    meta = {"fmt": fmt, "rounds": rounds, "max_retries": max_retries, "max_new_tokens": max_new_tokens,
            "apply_mode": apply_mode, "test_timeout": test_timeout,
            "generation_seconds": round(sum(r["seconds"] for r in rounds), 1)}
    return rows, meta


def environment_info() -> dict:
    """Versions of Python, the main libraries and the GPUs, recorded in each run configuration."""
    info = {"python": sys.version.split()[0], "platform": platform.platform(), "editfmt": __version__}
    for mod in ("torch", "transformers", "datasets", "numpy", "pandas"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:
            pass
    try:
        import torch
        info["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except Exception:
        pass
    return info


def save_jsonl(path: str, rows) -> None:
    """Write one JSON object per line."""
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_jsonl(path: str) -> list[dict]:
    """Read a JSON Lines file."""
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]

# =========================================================================
# Offline analysis of the logs
# =========================================================================

def _flat(rows):
    """One-row-per-problem table of the logged results, without the attempts."""
    import pandas as pd
    keep = ["pid", "task_id", "style", "change_kind", "fmt", "n_attempts", "applied_first",
            "strict_ok_first", "applied", "passed", "input_tokens", "output_tokens", "total_tokens",
            "first_error", "final_error", "test_status"]
    return pd.DataFrame([{k: r[k] for k in keep} for r in rows])


def summary_table(rows, by=("fmt",)):
    """Success, application and token statistics, grouped by ``by``."""
    df = _flat(rows)
    g = df.groupby(list(by))
    out = g.agg(n=("pid", "size"), pass_at_1=("passed", "mean"),
                applied_first=("applied_first", "mean"), strict_applied_first=("strict_ok_first", "mean"),
                applied_final=("applied", "mean"), retried=("n_attempts", lambda s: (s > 1).mean()),
                input_tokens=("input_tokens", "mean"), output_tokens=("output_tokens", "mean"),
                total_tokens=("total_tokens", "mean"), solved=("passed", "sum"),
                sum_tokens=("total_tokens", "sum"))
    out["tokens_per_solved_task"] = out["sum_tokens"] / out["solved"].clip(lower=1)
    return out.drop(columns=["sum_tokens"]).round(3)


def error_table(rows):
    """Number of problems per first-attempt error and format."""
    df = _flat(rows)
    return df.groupby(["fmt", "first_error"], dropna=False).size().unstack(0).fillna(0).astype(int)


def strategy_outcomes(rows, feats: Optional[dict] = None, threshold_tokens: int = 300):
    """Replay selection strategies from the logs, without new generations.

    Strategies: ``always_whole``; ``always_sr``; ``cascade_sr_then_whole`` (search/replace, then a whole-file
    rewrite if the blocks cannot be applied after retries); ``rule_<threshold>`` (whole file below
    ``threshold_tokens`` tokens of file, search/replace above; a practitioners' rule, computed when ``feats``
    is given); ``oracle`` (the cheapest format among those that succeed, known only after the fact).

    Returns:
        A table with one row per problem and strategy.
    """
    import pandas as pd
    df = _flat(rows)
    piv = {f: df[df.fmt == f].set_index("pid") for f in FORMATS}
    common = sorted(set(piv["whole"].index) & set(piv["sr"].index))
    out = []
    for pid in common:
        w, s = piv["whole"].loc[pid], piv["sr"].loc[pid]
        base = {"pid": pid, "task_id": w.task_id, "style": w["style"]}

        def rec(name, passed, tin, tout):
            out.append({**base, "strategy": name, "passed": bool(passed),
                        "input_tokens": int(tin), "output_tokens": int(tout)})
        rec("always_whole", w.passed, w.input_tokens, w.output_tokens)
        rec("always_sr", s.passed, s.input_tokens, s.output_tokens)
        if s.applied:
            rec("cascade_sr_then_whole", s.passed, s.input_tokens, s.output_tokens)
        else:
            rec("cascade_sr_then_whole", w.passed, s.input_tokens + w.input_tokens,
                s.output_tokens + w.output_tokens)
        if feats is not None:
            pick = w if feats[pid]["before_tokens"] < threshold_tokens else s
            rec(f"rule_{threshold_tokens}", pick.passed, pick.input_tokens, pick.output_tokens)
        ok = [x for x in (w, s) if x.passed]
        cand = ok if ok else [w, s]
        best = min(cand, key=lambda x: x.input_tokens + x.output_tokens)
        rec("oracle", best.passed, best.input_tokens, best.output_tokens)
    return pd.DataFrame(out)


def cluster_bootstrap(df, stat, B: int = 2000, seed: int = 0, cluster: str = "task_id"):
    """95% confidence interval of ``stat`` by resampling tasks (both styles of a task stay together).

    Returns:
        ``(estimate, low, high)``.
    """
    import numpy as np
    rng = np.random.default_rng(seed)
    groups = {k: g for k, g in df.groupby(cluster)}
    keys = list(groups)
    vals = []
    for _ in range(B):
        pick = rng.choice(len(keys), size=len(keys), replace=True)
        vals.append(stat(pd_concat([groups[keys[i]] for i in pick])))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(stat(df)), float(lo), float(hi)


def pd_concat(frames):
    """Concatenate data frames with a fresh index."""
    import pandas as pd
    return pd.concat(frames, ignore_index=True)


def strategy_table(strat_df, w_out=(1.0, 5.0), B: int = 2000, seed: int = 0):
    """pass@1, tokens and weighted cost per solved task for each strategy, with task-cluster intervals.

    The weighted cost of a problem is ``input_tokens + w * output_tokens`` for each ``w`` in ``w_out``.
    """
    import pandas as pd
    res = []
    for name, g in strat_df.groupby("strategy", sort=False):
        row = {"strategy": name, "n": len(g)}
        m, lo, hi = cluster_bootstrap(g, lambda d: d.passed.mean(), B, seed)
        row.update(pass_at_1=round(m, 3), pass_CI95=f"[{lo:.3f}, {hi:.3f}]")
        row["input_tokens"] = round(g.input_tokens.mean(), 1)
        row["output_tokens"] = round(g.output_tokens.mean(), 1)
        for w in w_out:
            def cost_per_solved(d, w=w):
                return (d.input_tokens + w * d.output_tokens).sum() / max(1, d.passed.sum())
            m, lo, hi = cluster_bootstrap(g, cost_per_solved, B, seed)
            row[f"cost_per_solved_w{w:g}"] = round(m, 1)
            row[f"CI95_w{w:g}"] = f"[{lo:.0f}, {hi:.0f}]"
        res.append(row)
    return pd.DataFrame(res).set_index("strategy")


def paired_test(rows, B: int = 2000, seed: int = 0) -> dict:
    """Paired comparison of whole and sr: exact McNemar test on pass@1, intervals of token differences."""
    import pandas as pd
    from scipy.stats import binomtest
    df = _flat(rows)
    w = df[df.fmt == "whole"].set_index("pid")
    s = df[df.fmt == "sr"].set_index("pid")
    common = w.index.intersection(s.index)
    w, s = w.loc[common], s.loc[common]
    b = int((w.passed & ~s.passed).sum())   # whole passes, sr fails
    c = int((~w.passed & s.passed).sum())
    p = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    d = pd.DataFrame({"task_id": w.task_id.values,
                      "dpass": (s.passed.astype(int) - w.passed.astype(int)).values,
                      "dout": (s.output_tokens - w.output_tokens).values,
                      "dtot": (s.total_tokens - w.total_tokens).values})
    out = {"n_problems": len(common), "whole_only": b, "sr_only": c, "mcnemar_p": round(float(p), 4)}
    for col, lab in (("dpass", "diff_pass_sr_minus_whole"), ("dout", "diff_output_tokens"),
                     ("dtot", "diff_total_tokens")):
        m, lo, hi = cluster_bootstrap(d, lambda x, col=col: x[col].mean(), B, seed)
        out[lab] = f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]" if col == "dpass" else f"{m:+.1f} [{lo:+.1f}, {hi:+.1f}]"
    return out
