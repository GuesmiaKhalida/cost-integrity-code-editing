"""Adapted prompt for a model that does not follow the frozen output format (sensitivity run only).

Under the frozen prompts (``editfmt`` v0.3.0), DeepSeek-Coder-6.7B-Instruct answered most whole-file requests on
padded files with prose and only the edited part of the file, and most search/replace requests without any
SEARCH/REPLACE block. Variant ``adapted-a1`` changes two things, chosen from these failure modes before the run
and not tuned on any result:

1. A reminder of the required output, appended to the last user turn of every request (first attempt and retry).
2. A prefill: the assistant answer starts with the opening of the required format (file name and code fence, plus
   the SEARCH marker for search/replace), and the model continues from there. The prefill belongs to the prompt,
   so its tokens are counted as input; it is put back in front of the generated text before the answer is parsed,
   so that extraction, application, verification and tests are exactly those of the frozen protocol.

The system prompt, the one-shot example, the instructions, the verifier, the retry message, the decoding settings
and the token limits are unchanged. ``adapt`` modifies a backend in place, so the main study (which never calls
it) is unaffected.
"""
import editfmt as E

__version__ = "a1"
VARIANT = "adapted-a1"

REMINDER = {
    "whole": (f"Reply with the complete updated file {E.FILENAME}: every line of it, including the lines you do not "
              "change, in a single fenced code block, without any prose."),
    "sr": ("Reply only with SEARCH/REPLACE blocks in the format above. Do not rewrite the whole file and do not "
           "write any prose."),
}
PREFILL = {
    "whole": f"{E.FILENAME}\n```python\n",
    "sr": f"{E.FILENAME}\n```python\n<<<<<<< SEARCH\n",
}


def fmt_of(messages) -> str:
    """Output format requested by a conversation, read from its system prompt."""
    return "whole" if messages[0]["content"] == E.SYSTEM["whole"] else "sr"


def remind(messages) -> list[dict]:
    """Copy of the conversation with the format reminder appended to its last user turn."""
    out = [dict(m) for m in messages]
    last = max(i for i, m in enumerate(out) if m["role"] == "user")
    out[last]["content"] = out[last]["content"].rstrip() + "\n\n" + REMINDER[fmt_of(messages)]
    return out


def adapt(backend, variant: str = VARIANT):
    """Apply the adapted prompt to ``backend`` in place and return it.

    For a backend that renders prompts (``render``), the reminder and the prefill enter the rendered prompt, and
    therefore the input token count and the generation cache key. Offline backends without ``render`` receive the
    conversation unchanged. In both cases, the prefill is put back in front of every generated text.

    Args:
        backend: Object with ``generate(convs, max_new_tokens)``, ``count_input_tokens(messages)`` and ``settings``.
        variant: Name of the variant; only ``"adapted-a1"`` exists.

    Returns:
        The same backend, with ``settings["prompt_variant"]`` recorded.
    """
    assert variant == VARIANT, f"unknown prompt variant: {variant}"
    if hasattr(backend, "render"):
        render = backend.render
        backend.render = lambda messages: render(remind(messages)) + PREFILL[fmt_of(messages)]
    generate = backend.generate

    def generate_with_prefill(convs, max_new_tokens):
        res = generate(convs, max_new_tokens)
        return [dict(r, text=PREFILL[fmt_of(c)] + r["text"]) for c, r in zip(convs, res)]

    backend.generate = generate_with_prefill
    backend.settings = {**backend.settings, "prompt_variant": variant}
    return backend
