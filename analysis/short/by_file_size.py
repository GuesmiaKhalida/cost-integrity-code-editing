"""Short files, 7B and 14B: success, output length and relative cost by file size.

The cost per solved task uses w = 5 and a static prompt prefix charged at 10% (prompt caching).
"""
import os as _os
ROOT = _os.environ.get("EDITPLAN_ROOT") or _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
exec(open(ROOT + "/analysis/short/model_sizes.py").read().split('if __name__ == "__main__":')[0])
bins = [(0, 150), (150, 300), (300, 600), (600, 10**6)]
for name in ("7B", "14B (4 bits)"):
    W, S, F = load(MODELS[name]); P = sorted(W)
    print(f"\n=== {name}: by file size (tokens) ===")
    for lo, hi in bins:
        q = [p for p in P if lo <= F.loc[p, "before_tokens"] < hi]
        pw = np.mean([W[p]["passed"] for p in q]); ps = np.mean([S[p]["passed"] for p in q]); ap = np.mean([S[p]["applied"] for p in q])
        ow = np.mean([W[p]["attempts"][0]["output_tokens"] for p in q]); os_ = np.mean([S[p]["attempts"][0]["output_tokens"] for p in q if S[p]["attempts"][0]["ok"]] or [np.nan])
        # cost per solved task with output x5 and the static prefix cached at 10%
        st = {"whole": 436.0, "sr": 663.0}
        cw = lambda r: r["attempts"][0]["input_tokens"] - 0.9 * st["whole"] + 5 * r["attempts"][0]["output_tokens"]
        cs = lambda r: sum((x["input_tokens"] - 0.9 * st["sr"]) if i == 0 else x["input_tokens"] for i, x in enumerate(r["attempts"])) + 5 * r["output_tokens"]
        tw = sum(cw(W[p]) for p in q) / max(1, sum(W[p]["passed"] for p in q)); ts = sum(cs(S[p]) for p in q) / max(1, sum(S[p]["passed"] for p in q))
        print(f"  [{lo:4d}, {hi if hi < 10**6 else 'max':>4}) n={len(q):3d} | pass whole {pw:.2f} sr {ps:.2f} (sr applied {ap:.2f}) | output whole {ow:4.0f} sr {os_:4.0f} | TPR sr/whole (w=5, cache) {ts/tw:.2f}")
