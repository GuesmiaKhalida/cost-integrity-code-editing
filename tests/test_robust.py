"""Offline tests of longfiles.RobustBackend: batch splitting, cache resumption and out-of-memory handling."""
import sys, os, types, json
sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src')]
import longfiles as LF

class FakeOOM(Exception): pass
fake_torch = types.SimpleNamespace(cuda=types.SimpleNamespace(
    OutOfMemoryError=FakeOOM, is_available=lambda: False, device_count=lambda: 0, empty_cache=lambda: None))

def make(cache_path, inputs=(), limit=2):
    """Backend whose generation fails with a simulated out-of-memory error above `limit` prompts."""
    b = LF.RobustBackend.__new__(LF.RobustBackend)
    b.torch, b.batch_size, b.calls = fake_torch, 8, []
    b.settings = {"model_id": "m", "model_revision": "r", "load_4bit": True}
    b.render = lambda msgs: msgs[-1]["content"]
    def gb(texts, mnt):
        b.calls.append(len(texts))
        if len(texts) > limit:
            raise FakeOOM()
        return [{"text": "OUT:" + t, "output_tokens": len(t), "finish": "stop"} for t in texts]
    b._gen_batch = gb
    b._setup_cache(cache_path, inputs)
    return b

import tempfile
TMP = tempfile.mkdtemp()
p = os.path.join(TMP, "cache.jsonl")
if os.path.exists(p): os.remove(p)
convs = [[{"role": "user", "content": "x" * (20 - i)}] for i in range(11)]
b = make(p)
out = b.generate(convs, 100)
assert [o["text"] for o in out] == ["OUT:" + c[0]["content"] for c in convs], "wrong order or content"
print("calls (attempted batch sizes):", b.calls)
assert sum(1 for _ in open(p)) == 11
# resumption: new backend, same cache -> no generation
b2 = make(None, inputs=[p])
out2 = b2.generate(convs, 100)
assert b2.calls == [] and out2 == out and b2.cache_hits == 11
# different token limit -> no reuse
b3 = make(None, inputs=[p]); b3.generate(convs[:2], 200); assert b3.calls, "the key must depend on the token limit"
# a single prompt that does not fit -> recorded as "oom", no stop, not cached
q = os.path.join(TMP, "cache_oom.jsonl")
if os.path.exists(q): os.remove(q)
b4 = make(q, limit=0)
out4 = b4.generate(convs[:3], 100)
assert [o["finish"] for o in out4] == ["oom"] * 3 and b4.oom_count == 3
assert not os.path.exists(q) or sum(1 for _ in open(q)) == 0, "a memory failure must not be cached"
# rerun with enough memory: the three prompts are generated again
b5 = make(None, inputs=[q], limit=2); out5 = b5.generate(convs[:3], 100)
assert all(o["finish"] == "stop" for o in out5) and b5.cache_hits == 0
# SDPA patch: returns a status without raising
print("patch:", LF.patch_sdpa_gqa(fake_torch))
print("ALL TESTS PASSED")
