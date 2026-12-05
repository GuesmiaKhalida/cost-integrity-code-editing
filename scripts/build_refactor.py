"""Build the real-file check set from Aider's refactoring benchmark.

usage: python scripts/build_refactor.py <refactor-benchmark checkout> [output]   (default output: data/aider_refactor.jsonl)

Source: https://github.com/Aider-AI/refactor-benchmark, commit c90dfb67d829f4da2759955a69111fc5f3b0e0fd (89 tasks
taken from popular open-source Python repositories, Apache License 2.0 for the benchmark; each source file keeps the
licence of its original project). Each task asks to move a method that does not use ``self`` out of its class, as a
top-level function with the same name, and to update the calls.

Selection rule: the tasks whose source file has at most 16,000 characters (about 4,500 tokens), so that a whole-file
answer fits in the output limit of the notebook. For each selected task the record holds the file, the instruction
(``.docs/instructions.md``), the parameters of the benchmark's check (method and class names, numbers of AST nodes)
and a reference solution built mechanically: the method is removed from the class, its ``self`` parameter is dropped,
it is appended to the module as a top-level function, and ``self.<method>`` becomes ``<method>``. The reference is
used for the pipeline checks (reference blocks, oracle model); it is not shown to the models.
"""
import ast
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import refactorfiles as RF  # noqa: E402

SOURCE_COMMIT = "c90dfb67d829f4da2759955a69111fc5f3b0e0fd"
MAX_CHARS = 16000


def check_parameters(test_source: str) -> dict:
    """Method, class and AST-node counts written in a task's test file."""
    get = lambda key: re.search(rf"^\s*{key} = (.+)$", test_source, re.M).group(1).strip().strip("\"'")
    return {"method": get("method"), "method_children": int(get("method_children")),
            "class_name": get("class_name"), "class_children": int(get("class_children"))}


def reference_solution(before: str, method: str, class_name: str) -> str:
    """Refactored file: the method moved out of its class as a top-level function without ``self``."""
    tree = ast.parse(before)
    cls = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == class_name)
    node = next(b for b in cls.body if isinstance(b, (ast.FunctionDef, ast.AsyncFunctionDef)) and b.name == method)
    lines = before.split("\n")
    start = min([d.lineno for d in node.decorator_list] + [node.lineno]) - 1
    end = node.end_lineno
    indent = re.match(r"\s*", lines[node.lineno - 1]).group(0)
    body = [l[len(indent):] if l.startswith(indent) else l.lstrip() for l in lines[start:end]]
    func = ast.parse("\n".join(body)).body[0]
    if func.args.args and func.args.args[0].arg == "self":
        func.args.args = func.args.args[1:]
    func_src = ast.unparse(func)
    rest = lines[:start] + lines[end:]
    rest_src = re.sub(rf"\bself\.{re.escape(method)}\b", method, "\n".join(rest))
    return rest_src.rstrip() + "\n\n\n" + func_src + "\n"


def main(src_dir: str, out_path: str):
    records = []
    for d in sorted(glob.glob(os.path.join(src_dir, "refactor-benchmark", "*"))):
        task = os.path.basename(d)
        test = glob.glob(os.path.join(d, "*_test.py"))[0]
        source_path = test[:-len("_test.py")] + ".py"
        before = open(source_path, encoding="utf-8").read()
        if len(before) > MAX_CHARS:
            continue
        params = check_parameters(open(test, encoding="utf-8").read())
        instruction = open(os.path.join(d, ".docs", "instructions.md"), encoding="utf-8").read().strip()
        instruction = re.sub(r"^#[^\n]*\n+", "", instruction).strip()   # drop the Markdown title line
        after = reference_solution(before, params["method"], params["class_name"])
        rec = {"task_id": task, "file_name": os.path.basename(source_path), "chars": len(before),
               "instruction": instruction, "before": before, "after": after, **params}
        ok_after, why = RF.check_refactor(after, rec)
        ok_before, _ = RF.check_refactor(before, rec)
        assert ok_after, f"{task}: reference fails the check ({why})"
        assert not ok_before, f"{task}: the original file already passes the check"
        assert RF.surrounding_intact(after, rec) and RF.surrounding_intact(before, rec), f"{task}: integrity check of the reference"
        records.append(rec)
    with open(out_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(records)} tasks written to {out_path} (source commit {SOURCE_COMMIT[:12]}, files of at most {MAX_CHARS} characters)")


if __name__ == "__main__":
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else os.path.join(root, "data", "aider_refactor.jsonl"))
