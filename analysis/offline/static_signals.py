"""Static failure guard for applied search/replace answers, and routing by task complexity versus file length.

Guard: among applied sr answers, predict "fails the tests" from signals observable WITHOUT the tests or the
reference: number of blocks, output length relative to the file, changed lines relative to the instruction,
definitions named in the instruction but left untouched, deleted definitions, new pyflakes warnings, retry used,
instruction style.
Routing: predict before generation whether sr is the best plan (correct and cheaper than the whole file, or the
only correct one) at w = 5 with a cached prefix: file length alone, length plus complexity signals known before
generation, and an explanatory bound that adds features of the reference (not allowed for routing).
Evaluation: AUROC in task-grouped cross-validation (5 folds, 20 repetitions) WITHIN the exploration half.
The confirmation half is not used.
"""
import os as _os
ROOT = _os.environ.get("EDITPLAN_ROOT") or _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys, ast, re, io, warnings
sys.path.insert(0, ROOT + "/analysis/offline")
from common import *
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from pyflakes.api import check
from pyflakes.reporter import Reporter
warnings.filterwarnings("ignore")

def flakes(code):
    """Number of pyflakes warnings of a program (99 if pyflakes fails)."""
    out, err = io.StringIO(), io.StringIO()
    try: return check(code, "x.py", Reporter(out, err))
    except Exception: return 99

def defs_spans(code):
    """Line span of each function or class definition, by name."""
    try: tree = ast.parse(code)
    except SyntaxError: return {}
    sp = {}
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            sp.setdefault(n.name, (n.lineno - 1, n.end_lineno))
    return sp

def gate_features(p, r, F):
    """Signals of an applied sr answer that are observable without the tests or the reference."""
    before, code, instr = PB[p]["before"], r["final_code"], PB[p]["instruction"]
    bl, cl = E.to_lines(before), E.to_lines(code)
    hs = [o for o in difflib.SequenceMatcher(None, bl, cl, autojunk=False).get_opcodes() if o[0] != "equal"]
    changed = sum(max(i2 - i1, j2 - j1) for _, i1, i2, j1, j2 in hs)
    sp = defs_spans(before); words = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", instr))
    named = [n for n in sp if n in words]
    touched = lambda s: any(i1 < s[1] + 1 and i2 >= s[0] - 0 for _, i1, i2, _, _ in hs)
    untouched = sum(not touched(sp[n]) for n in named)
    removed = len(set(sp) - set(defs_spans(code)))
    a = r["attempts"][-1]
    return {"n_blocks": a["n_blocks"] or 0,
            "output_over_file": r["attempts"][-1]["output_tokens"] / max(1, F.loc[p, "before_tokens"]),
            "changed_lines_over_instr": changed / max(1, F.loc[p, "instr_tokens"]),
            "named_untouched": untouched, "named_untouched_frac": untouched / max(1, len(named)),
            "deleted_definitions": removed,
            "new_pyflakes": max(0, flakes(code) - flakes(before)),
            "retry": int(r["n_attempts"] > 1), "lazy": int(p.endswith("::lazy"))}

def cv_auc(X, y, groups, reps=20):
    """Mean and standard deviation of the AUROC of a logistic regression in task-grouped 5-fold cross-validation."""
    X, y, groups = np.asarray(X, float), np.asarray(y), np.asarray(groups)
    if len(set(y)) < 2: return float("nan"), float("nan")
    aucs = []
    ug = np.unique(groups)
    for rep in range(reps):
        perm = dict(zip(ug, np.random.default_rng(rep).permutation(len(ug))))
        g2 = np.array([perm[g] for g in groups])
        pred = np.zeros(len(y))
        for tr, te in GroupKFold(5).split(X, y, g2):
            if len(set(y[tr])) < 2: pred[te] = y[tr].mean(); continue
            mdl = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000)).fit(X[tr], y[tr])
            pred[te] = mdl.predict_proba(X[te])[:, 1]
        aucs.append(roc_auc_score(y, pred))
    return float(np.mean(aucs)), float(np.std(aucs))

def static_prefix(X, F, P):
    """Median number of input tokens of the static prompt prefix (instructions and example)."""
    return float(np.median([X[p]["attempts"][0]["input_tokens"] - F.loc[p, "before_tokens"] - F.loc[p, "instr_tokens"] for p in P]))

if __name__ == "__main__":
    for model in ("7B", "14B"):
        W, S, F = load(model)
        P = half(sorted(W), "exploration")
        # ---- static guard
        ap = [p for p in P if S[p]["final_code"] is not None]
        rows = pd.DataFrame([{**gate_features(p, S[p], F), "wrong": int(not S[p]["passed"]), "task": S[p]["task_id"]} for p in ap])
        feats = [c for c in rows.columns if c not in ("wrong", "task")]
        print(f"\n=== {model} | exploration half | static guard: {len(ap)} applied sr answers, {rows.wrong.sum()} wrong")
        for c in feats:
            if rows[c].nunique() > 1: print(f"   AUROC alone {c:28s} {roc_auc_score(rows.wrong, rows[c]):.2f}")
        m_, s_ = cv_auc(rows[feats], rows.wrong, rows.task)
        print(f"   logistic regression, grouped cross-validation: AUROC {m_:.2f} (+/- {s_:.2f} across fold draws)")
        # ---- complexity versus length
        stw, sts = static_prefix(W, F, P), static_prefix(S, F, P)
        def cost(X, p, st, w=5, cache=0.1):
            """Weighted cost of a logged result with the static prefix cached on the first attempt."""
            c = 0
            for i, a in enumerate(X[p]["attempts"]):
                inp = a["input_tokens"] - st + cache * st if i == 0 else a["input_tokens"]
                c += inp + w * a["output_tokens"]
            return c
        y = [int(S[p]["passed"] and (not W[p]["passed"] or cost(S, p, sts) < cost(W, p, stw))) for p in P]
        G = [W[p]["task_id"] for p in P]
        base = pd.DataFrame({"log_length": [np.log(F.loc[p, "before_tokens"]) for p in P],
                             "instr_tokens": [F.loc[p, "instr_tokens"] for p in P],
                             "n_defs": [F.loc[p, "n_defs"] for p in P],
                             "named_definitions": [F.loc[p, "instr_named_defs"] for p in P],
                             "lazy": [int(p.endswith("::lazy")) for p in P],
                             "reference_regions": [F.loc[p, "gold_hunks"] for p in P],
                             "reference_changed_share": [F.loc[p, "gold_frac_changed"] for p in P]})
        print(f"   routing: sr best plan (w = 5, cache) in {sum(y)}/{len(y)} problems")
        for lab, cols in (("length alone", ["log_length"]),
                          ("length + complexity known before generation", ["log_length", "instr_tokens", "n_defs", "named_definitions", "lazy"]),
                          ("explanatory bound (+ reference, not allowed for routing)", list(base.columns))):
            m_, s_ = cv_auc(base[cols], y, G)
            print(f"   {lab:58s} AUROC {m_:.2f} (+/- {s_:.2f})")
