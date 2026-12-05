"""Offline end-to-end check of the adapted prompt (src/adaptedprompt.py) with an oracle that continues the prefill.

A fake backend renders conversations as plain text and answers, for each problem, the reference solution in the
requested format minus the prefill. The adapted backend must (1) put the reminder in the rendered prompt and end it
with the prefill, (2) count these tokens as input, and (3) give back answers that pass the strict criterion for every
problem in both formats, as the oracle does under the frozen prompts.

usage: python3 tests/test_adapted_prompt.py [n_problems]
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import editfmt as E
import longfiles as LF
import adaptedprompt as AP


class RenderedOracle(E.ScriptedBackend):
    """Offline backend with a ``render`` step; answers the reference solution after the prefill."""

    def __init__(self, problems):
        self.by_user = {E.user_message(p["before"], p["instruction"]): p for p in problems}
        self.prompts = []
        super().__init__(fn=None)

    def render(self, messages):
        return "\n\n".join(f"<{m['role']}>\n{m['content']}" for m in messages) + "\n<assistant>\n"

    def count_input_tokens(self, messages):
        return self.count_tokens(self.render(messages))

    def generate(self, convs, max_new_tokens):
        out = []
        for c in convs:
            text = self.render(c)
            self.prompts.append(text)
            fmt = AP.fmt_of(c)
            p = next(v for k, v in self.by_user.items() if k in text)
            full = (E.format_whole(p["after"]) if fmt == "whole"
                    else E.format_sr_fenced(E.gold_sr_blocks(p["before"], p["after"])))
            assert full.startswith(AP.PREFILL[fmt]), "the reference answer does not start with the prefill"
            cont = full[len(AP.PREFILL[fmt]):]
            out.append({"text": cont, "output_tokens": self.count_tokens(cont), "finish": "stop"})
        return out


def main(n=6):
    problems = LF.select_shard(LF.load_long(os.path.join(ROOT, "data", "canitedit_long.jsonl"),
                                            styles=["descriptive"], levels=[2000]), "confirmation")[:n]
    for fmt in E.FORMATS:
        backend = AP.adapt(RenderedOracle(problems))
        rows, meta = E.run_format(problems, fmt, backend, max_retries=1, max_new_tokens=4096, log=lambda *a, **k: None)
        rows = LF.add_integrity(rows, problems)
        last = backend.prompts[-1]
        assert last.endswith("<assistant>\n" + AP.PREFILL[fmt]), "the rendered prompt must end with the prefill"
        assert AP.REMINDER[fmt] in last, "the reminder must be in the last user turn"
        assert backend.settings["prompt_variant"] == AP.VARIANT
        ok = sum(r["passed_strict"] for r in rows)
        print(f"{fmt:5s}: strict success {ok}/{len(rows)}, first attempts applied {sum(r['applied'] for r in rows)}")
        assert ok == len(rows), "the oracle must pass every problem"
    print("adapted prompt: offline check passed")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 6)
