"""Long-file extension of CanItEdit: data loading, frozen task split, integrity check and generation backend.

* ``load_long`` turns ``canitedit_long.jsonl`` into problems in the format used by ``editfmt``.
* ``SPLIT`` is the exploration/confirmation split of the tasks.
* ``padding_intact`` and ``add_integrity`` implement the integrity check: every piece of surrounding code must
  remain in the final program, unchanged up to whitespace. An edit that deletes or rewrites code unrelated to
  the request fails the strict criterion even when the tests pass.
* ``RobustBackend`` extends ``editfmt.HFBackend`` with memory handling, a resumable cache and progress reports.
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import time

import editfmt as E

__version__ = "0.3"

# Exploration/confirmation split, frozen before any analysis by half (data/split.json). The unit is the task:
# both lengths and both instruction styles of a task stay in the same half.
SPLIT = {"exploration": ["101_house_prices", "105_descent_methods", "106_conways_game", "107_multiindex_sort", "110_integration", "111_coprime_euler", "112_elliptic_curves", "114_grid_world_dp", "116_cfg", "119_pollards_rho_factorization", "11_fibonacci", "12_linkedlist_sort", "13_maze_solver", "16_interpreter", "17_quiz", "19_traffic_analysis", "24_tree_abstractions", "26_kl_divergence", "28_password_strength_checker", "2_cov_corr", "31_bookkeeping", "34_oop_refactor", "35_topological_sort", "36_strongly_connected", "37_dijkstras", "3_hello_world", "49_binary_search", "4_tensor_operations", "50_syllable_count", "51_managers_manager", "52_magic_square", "54_strategy", "58_dependency_solver", "59_standard_scaling", "65_tournament_tree", "66_product_analysis", "72_disjoint_cycles", "76_memory_alloc", "79_int_to_key", "80_circular_queue", "81_linked_list_debug", "87_documentation", "88_correlation_clustering", "90_dna_transcriber", "91_interest_calculator", "92_heron_area", "94_knn", "97_nash_equilibrium", "99_secondary_keys", "9_sorting"], "confirmation": ["100_pandas_apply", "102_nfa", "103_postfix", "104_filesystem", "10_csv_parser", "113_schnorr_zk", "115_arrangement_selections", "117_matrix", "118_principal_component_analysis", "120_summary_statistics", "14_matrix_operations", "15_pandas_random_data", "18_deck_of_cards", "1_cipher", "20_html_parser", "21_dijkstra_bellman", "22_diff_format", "23_bpe_tokenizer", "25_sudoku_solver", "29_genetic_algorithm", "30_cross_correlation", "32_markov_transition", "33_genetic_algorithm_2", "38_high_order", "39_vowel_count", "40_adjacency", "41_group_theory", "44_html_to_markdown", "45_double_consonant", "46_consonants_within", "48_max_sum_subarray", "53_minimax_to_alphabeta", "56_interference_vars", "57_string_formatter", "61_ridge_regression", "63_knary_trees", "67_test_invariants", "68_prime_numbers_problem", "6_locked_box", "70_sieve_of_eratosthenes", "71_euclidean_algorithm", "73_permutation_equality", "77_step_counter", "7_temperature_converter", "85_dpll", "86_pyast", "89_palindrome_detector", "8_vector_lib", "95_dbscan", "96_distribution_clustering", "98_encoder_decoder_dataset"]}
SPLIT_FINGERPRINT = "4725b7356fff9456"


def split_fingerprint(split: dict = SPLIT) -> str:
    """Short SHA-256 fingerprint of the two task lists of the split."""
    return hashlib.sha256(json.dumps([split["exploration"], split["confirmation"]]).encode()).hexdigest()[:16]


def select_shard(problems: list[dict], shard: str) -> list[dict]:
    """Keep the problems of one half: ``"exploration"``, ``"confirmation"``, or ``"all"`` for every task."""
    if shard == "all":
        return list(problems)
    keep = set(SPLIT[shard])
    return [p for p in problems if p["task_id"] in keep]


def load_long(path: str, styles=("descriptive",), levels=None) -> list[dict]:
    """Load the long-file problems.

    Args:
        path: Path of ``canitedit_long.jsonl``.
        styles: Instruction styles to keep (one problem per record and style).
        levels: Length levels to keep (e.g. ``[2000]``); ``None`` keeps all levels.

    Returns:
        Problems with the fields of ``editfmt.canitedit_rows_to_problems`` plus ``level`` and ``padding``
        (the pieces of surrounding code).
    """
    problems = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if levels is not None and r["level"] not in levels:
                continue
            for style in styles:
                problems.append({
                    "pid": f"{r['full_name']}::{style}",
                    "task_id": r["task_id"],
                    "level": r["level"],
                    "style": style,
                    "change_kind": (r.get("taxonomy") or {}).get("change_kind"),
                    "instruction": r[f"instruction_{style}"],
                    "before": r["before"],
                    "after": r["after"],
                    "tests": r["tests"],
                    "padding": r["padding"],
                })
    return problems


def _norm(code: str) -> list[str]:
    """Non-blank lines with leading and trailing whitespace removed."""
    return [l.strip() for l in code.replace("\r\n", "\n").split("\n") if l.strip()]


def padding_intact(final_code: str | None, padding: list[str]) -> bool:
    """True if every piece of surrounding code appears contiguously in the final program.

    Blank lines and leading or trailing whitespace are ignored. A missing final program counts as not intact.
    """
    if final_code is None:
        return False
    hay = _norm(final_code)
    joined = "\n".join(hay)
    for piece in padding:
        needle = "\n".join(_norm(piece))
        if needle and needle not in joined:
            return False
    return True


def add_integrity(rows: list[dict], problems: list[dict]) -> list[dict]:
    """Add the integrity fields to result rows (in place).

    Adds ``level``, ``intact`` (surrounding code preserved), ``passed_tests_only`` (the test result) and
    ``passed_strict`` (tests passed and surrounding code intact), the main success criterion on long files.
    """
    pad = {p["pid"]: p["padding"] for p in problems}
    lvl = {p["pid"]: p["level"] for p in problems}
    for r in rows:
        r["level"] = lvl[r["pid"]]
        r["intact"] = padding_intact(r.get("final_code"), pad[r["pid"]])
        r["passed_tests_only"] = r["passed"]
        r["passed_strict"] = bool(r["passed"] and r["intact"])
    return rows


def patch_sdpa_gqa(torch) -> str:
    """Keep the memory-efficient attention kernel for grouped-query attention on GPUs without FlashAttention.

    Without an attention mask (a single prompt, or a batch without padding), transformers asks PyTorch's
    ``scaled_dot_product_attention`` for grouped-query attention (``enable_gqa=True``). On GPUs without
    FlashAttention (e.g. NVIDIA T4, compute capability 7.5), only the math kernel supports this mode, and it
    materializes the full attention matrix in float32. This function makes transformers repeat the key/value
    heads instead, which keeps the memory-efficient kernel. Padded batches already take that path, and models
    without grouped-query attention are not affected.

    Returns:
        A short status, recorded in the run configuration.
    """
    try:
        import transformers.integrations.sdpa_attention as sdpa
    except Exception as e:
        return f"not applied ({type(e).__name__})"
    if not hasattr(sdpa, "use_gqa_in_sdpa"):
        return "not needed (transformers version without enable_gqa)"
    if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8:
        return "not needed (GPU with FlashAttention)"
    sdpa.use_gqa_in_sdpa = lambda *a, **k: False
    return "applied"


class RobustBackend(E.HFBackend):
    """``editfmt.HFBackend`` with the same generation settings, plus memory handling, caching and progress reports.

    None of these additions changes the output generated for a given batch:

    * GPU memory: on out-of-memory, the memory of the failed attempt is released before the batch is split in
      two halves, and later batches start from the reduced size. A single prompt that still does not fit is
      recorded as a failed generation (``finish = "oom"``) and is not cached, so that it is retried when the
      run is resumed.
    * Resumption: each generation is appended to a JSON Lines cache as soon as it is finished. The key covers the
      model, its revision, the quantization, the token limit and the exact prompt text. A run given the cache of
      an interrupted run as input only produces the missing generations.
    * Progress: elapsed time and estimated remaining time after each batch.

    Args:
        cache_path: JSON Lines file where new generations are appended (``None`` disables writing).
        cache_inputs: Cache files of earlier runs to read before generating.
        *args, **kwargs: Passed to ``editfmt.HFBackend``.
    """

    def __init__(self, *args, cache_path: str | None = None, cache_inputs=(), **kwargs):
        super().__init__(*args, **kwargs)
        self._setup_cache(cache_path, cache_inputs)

    def _setup_cache(self, cache_path, cache_inputs=()):
        """Read the cache files (inputs first, then ``cache_path`` if it exists)."""
        self.cache_path, self.cache = cache_path, {}
        for path in list(cache_inputs) + ([cache_path] if cache_path else []):
            if path and os.path.exists(path):
                with open(path, encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            r = json.loads(line)
                            self.cache[r.pop("key")] = r
        self.cache_hits = 0

    def _key(self, text: str, max_new_tokens: int) -> str:
        """Cache key of a prompt for the current model settings and token limit."""
        s = self.settings
        ident = f"{s.get('model_id')}|{s.get('model_revision')}|{s.get('load_4bit')}|{max_new_tokens}|{text}"
        return hashlib.sha256(ident.encode()).hexdigest()[:32]

    def _store(self, key: str, res: dict):
        """Add a generation to the cache and append it to ``cache_path`` (flushed to disk)."""
        self.cache[key] = dict(res)
        if self.cache_path:
            with open(self.cache_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, **res}, ensure_ascii=False) + "\n")
                f.flush()
                os.fsync(f.fileno())

    def _free(self):
        """Release unused GPU memory on every device."""
        gc.collect()
        torch = self.torch
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                with torch.cuda.device(i):
                    torch.cuda.empty_cache()

    def _gen_safe(self, texts, max_new_tokens):
        """Generate a batch; on out-of-memory, release memory and split the batch in two halves."""
        oom = False
        try:
            return self._gen_batch(texts, max_new_tokens)
        except self.torch.cuda.OutOfMemoryError:
            oom = True
        if oom:   # outside the except block, so that the memory of the failed attempt can be released
            self._free()
            if len(texts) == 1:   # record the prompt as a failed generation instead of stopping the run
                self.oom_count = getattr(self, "oom_count", 0) + 1
                print(f"  !!! not enough GPU memory even for a single prompt ({len(texts[0])} characters): "
                      "recorded as a failure (finish = 'oom')", flush=True)
                return [{"text": "", "output_tokens": 0, "finish": "oom"}]
            h = len(texts) // 2
            if h < self.batch_size:
                self.batch_size = h   # later batches start from this size
            print(f"  not enough GPU memory for a batch of {len(texts)}: batch split in two "
                  f"(next batches: {self.batch_size})", flush=True)
            return self._gen_safe(texts[:h], max_new_tokens) + self._gen_safe(texts[h:], max_new_tokens)

    def generate(self, convs, max_new_tokens: int):
        """Generate one answer per conversation, reusing cached generations.

        Returns:
            One ``{"text", "output_tokens", "finish"}`` dictionary per conversation, in input order.
        """
        texts = [self.render(m) for m in convs]
        keys = [self._key(t, max_new_tokens) for t in texts]
        out = [dict(self.cache[k]) if k in self.cache else None for k in keys]
        todo = sorted((i for i in range(len(texts)) if out[i] is None), key=lambda i: len(texts[i]))
        hits = len(texts) - len(todo)
        self.cache_hits += hits
        if hits:
            print(f"  {hits} generation(s) taken from the cache, {len(todo)} to produce", flush=True)
        t0, done, li = time.time(), 0, 0
        while done < len(todo):
            idx = todo[done:done + self.batch_size]
            for i, r in zip(idx, self._gen_safe([texts[i] for i in idx], max_new_tokens)):
                out[i] = r
                if r.get("finish") != "oom":   # a memory failure is retried when the run is resumed
                    self._store(keys[i], r)
            done += len(idx); li += 1
            self._free()
            el = time.time() - t0
            print(f"  batch {li} done ({done}/{len(todo)}): {el / 60:.0f} min elapsed, about "
                  f"{el / done * (len(todo) - done) / 60:.0f} min left for this pass", flush=True)
        return out
