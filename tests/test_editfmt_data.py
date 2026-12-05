"""Synthetic tasks used to run the notebooks locally with a scripted backend (not used on Kaggle)."""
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
    {"full_name": "D_needs_missing_lib", "id": 4, "taxonomy": {"change_kind": "adaptive"},
     "before": "import missing_lib_xyz\n\ndef f():\n    return 1\n",
     "after": "import missing_lib_xyz\n\ndef f():\n    return 2\n",
     "tests": "assert f() == 2\n",
     "instruction_descriptive": "Return 2.", "instruction_lazy": "2"},
    {"full_name": "E_timed", "id": 5, "taxonomy": {"change_kind": "perfective"},
     "before": "def g():\n    return sum(range(10))\n",
     "after": "def g():\n    return 45\n",
     "tests": "import time\nt0 = time.perf_counter()\nassert g() == 45\nassert time.perf_counter() - t0 < 5\n",
     "instruction_descriptive": "Return the constant 45.", "instruction_lazy": "constant"},
]


def scripted_factory(problems, E):
    """Return a scripted answer function: reference answers, and one answer without blocks for C_fact."""
    by_key = {E.user_message(p["before"], p["instruction"]): p for p in problems}

    def fn(messages):
        p = by_key[messages[3]["content"]]
        attempt = (len(messages) - 4) // 2
        fmt = "whole" if messages[0]["content"] == E.SYSTEM["whole"] else "sr"
        if fmt == "whole":
            return f"```python\n{p['after']}```"
        if p["task_id"] == "C_fact" and attempt == 0:
            return "no blocks here"
        return E.format_sr(E.gold_sr_blocks(p["before"], p["after"]))
    return fn
