"""Long files: audit of the surrounding code and of the damage classes.

The surrounding code of a long file consists of ``before`` programs of other CanItEdit tasks, which may contain the
defects that their own instructions ask to fix. For every whole-file answer whose surrounding code is not intact,
this script reports its class (deletion, change of neighbouring code, change of form or order only) and splits the
changes into those confined to lines that the piece's own task modifies in its reference solution ("own-task
edit") and the others. It also counts the applied search/replace answers whose SEARCH blocks quote surrounding
code, and checks whether answers of the form-or-order class moved imports that the construction placed in the
middle of the file. Writes ``outputs/padding_audit.csv``.
"""
import os as _os
ROOT = _os.environ.get("EDITPLAN_ROOT") or _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys, re, json, glob, collections
sys.path[:0] = [ROOT + "/src"]
import pandas as pd, editfmt as E

nw = lambda c: [re.sub(r"\s+", "", l) for l in (c or "").replace("\r\n", "\n").split("\n") if l.strip()]
RAW = {}
for path in ("/data/canitedit_long.jsonl", "/data/canitedit_long_L500.jsonl"):   # 1,000/2,000-token and 500-token levels
    for line in open(ROOT + path):
        r = json.loads(line)
        RAW[(r["task_id"], r["level"])] = r
DS = pd.read_parquet(glob.glob(ROOT + "/data/canitedit/*.parquet")[0])
REQUESTED = {r["full_name"]: set(nw(r["before"])) - set(nw(r["after"])) for _, r in DS.iterrows()}
IMPORT = re.compile(r"^(import|from)\s")


def piece_changes(final_code, pr):
    """Per padding piece: (source task, lines of the piece missing from the final program, size of the piece)."""
    out = collections.Counter(nw(final_code))
    res = []
    for piece, src in zip(pr["padding"], pr["padding_tasks"]):
        need = collections.Counter(nw(piece))
        miss = [l for l, k in need.items() if out[l] < k]
        res.append((src, miss, len(need)))
    return res


def mid_file_imports(code):
    """True if an import statement appears after a top-level definition."""
    seen_def = False
    for l in (code or "").split("\n"):
        if l.startswith(("def ", "class ", "@")):
            seen_def = True
        elif seen_def and IMPORT.match(l):
            return True
    return False


rows = []
for d in sorted(glob.glob(ROOT + "/results/long/*")):
    tag = _os.path.basename(d)
    if not re.search(r"_L\d+_(exploration|confirmation)$", tag):
        continue   # repeated runs and prompt variants (suffix after the half) are analysed in sensitivity_runs.py
    W = {r["pid"]: r for r in E.load_jsonl(f"{d}/long_{tag}_whole.jsonl")}
    S = {r["pid"]: r for r in E.load_jsonl(f"{d}/long_{tag}_sr.jsonl")}
    counts = collections.Counter()
    for p, r in W.items():
        task, level = p.split("@")[0], int(p.split("@L")[1].split("::")[0])
        pr = RAW[(task, level)]
        if r["final_code"] is None:
            counts["not applied"] += 1
            continue
        if r["intact"]:
            counts["intact"] += 1
            continue
        ch = piece_changes(r["final_code"], pr)
        out = collections.Counter(nw(r["final_code"]))
        need = collections.Counter(l for pc in pr["padding"] for l in nw(pc))
        n_lost = sum(max(0, k - out[l]) for l, k in need.items())
        if n_lost >= 10:
            kind = "deletion"
        elif n_lost > 0:
            own = all(set(m) <= REQUESTED[src] for src, m, _ in ch if m)
            kind = "change (own-task edit)" if own else "change (other)"
        else:
            kind = "form or order" + (" (mid-file imports moved)" if mid_file_imports(pr["before"]) and not mid_file_imports(r["final_code"]) else "")
        counts[kind] += 1
        counts[kind + ", tests pass"] += int(r["passed_tests_only"])
    applied = [p for p, r in S.items() if r["final_code"] is not None]
    quoting = 0
    for p in applied:
        task, level = p.split("@")[0], int(p.split("@L")[1].split("::")[0])
        pad = {l for pc in RAW[(task, level)]["padding"] for l in nw(pc) if len(l) > 15}
        blocks = re.findall(r"<<<<<<< SEARCH\n(.*?)\n=======", S[p]["attempts"][-1]["raw"] or "", re.S)
        quoting += any(l in pad for b in blocks for l in nw(b))
    counts["sr applied"] = len(applied)
    counts["sr applied quoting surrounding code"] = quoting
    counts["sr applied not intact"] = sum(not S[p]["intact"] for p in applied)
    print(f"=== {tag}")
    for k in sorted(counts):
        print(f"  {k:48s} {counts[k]}")
    rows.append(dict(run=tag, **counts))
pd.DataFrame(rows).fillna(0).to_csv(ROOT + "/outputs/padding_audit.csv", index=False)
