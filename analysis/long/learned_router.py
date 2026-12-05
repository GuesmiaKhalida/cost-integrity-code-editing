"""Length threshold versus learned routers that see more features known before generation.

Each plan chooses, for every item, between rewriting the whole file and search/replace (logged informed retry).
Plans compared:
  - threshold, calibrated by length level (the planner's calibration procedure);
  - threshold, fine-grained sweep (lowest cost among thresholds losing at most 5 points);
  - logistic regression and a decision tree of depth 2, trained to predict the best format in hindsight (the
    oracle label) from the file length (log), the instruction length, the number of definitions in the file and
    the number of definitions named by the instruction; search/replace is chosen when the predicted probability
    exceeds a cutoff, set on the training items like the sweep (lowest cost among cutoffs losing at most 5 points);
  - the best-format oracle, as an unreachable bound.
Part 1: task-grouped 5-fold cross-validation within the exploration half, 20 random fold assignments; every plan
is fitted on the training folds only and judged on the pooled held-out predictions (cost per solved task relative
to always rewriting, and success difference). Part 2: every plan fitted on the whole exploration half and applied
to the confirmation half, with 95% bootstrap intervals by task. Writes ``outputs/learned_router.csv``.
"""
import os as _os, sys, warnings
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from planner_common import *
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
warnings.filterwarnings("ignore")

CUTOFFS = [0.1 * k for k in range(1, 10)] + [1.01]
REPS = 20
PLANS = ("threshold (levels)", "threshold (sweep)", "logistic regression", "decision tree", "oracle")


class Table:
    """Cost and success of both formats for every item, under one criterion and one price scenario."""

    def __init__(self, items, crit, kw):
        self.items = items
        rw = [run(i, False, False, crit, **kw) for i in items]
        rs = [run(i, True, False, crit, **kw) for i in items]
        self.cw, self.ow = np.array([c for c, _ in rw]), np.array([o for _, o in rw], float)
        self.cs, self.os = np.array([c for c, _ in rs]), np.array([o for _, o in rs], float)
        self.X = np.array([[i[f] for f in FEATURES] for i in items])
        self.L = np.array([i["L"] for i in items])
        self.y = np.array([(-o2, c2) < (-o1, c1) for c1, o1, c2, o2 in zip(self.cw, self.ow, self.cs, self.os)], int)
        self.task = np.array([i["task"] for i in items])

    def score(self, sr, idx=None):
        """(cost per solved task relative to always rewriting, success difference) of a choice vector."""
        idx = np.arange(len(sr)) if idx is None else idx
        sr = np.asarray(sr, bool)
        c = np.where(sr, self.cs[idx], self.cw[idx]).sum()
        o = np.where(sr, self.os[idx], self.ow[idx])
        return (c / max(1, o.sum())) / (self.cw[idx].sum() / max(1, self.ow[idx].sum())), o.mean() - self.ow[idx].mean()


def pick_cutoff(T, idx, prob):
    """Cutoff of lowest cost among those losing at most 5 points on the training items ``idx``."""
    best = (np.inf, 1.01)
    for c in CUTOFFS:
        r, d = T.score(prob >= c, idx)
        if d >= -MARGIN - 1e-12 and (r, -c) < (best[0], -best[1]):
            best = (r, c)
    return best[1]


def fit_plans(T, tr, crit, kw):
    """Plans fitted on the training items ``tr`` of table ``T``; each maps (table, item indices) to a choice vector."""
    train_items = [T.items[k] for k in tr]
    tau_l, _ = calibrate_levels(train_items, False, crit, **kw)
    tau_s, *_ = calibrate_sweep(train_items, False, crit, **kw)
    plans = {"threshold (levels)": lambda Q, idx: Q.L[idx] >= tau_l, "threshold (sweep)": lambda Q, idx: Q.L[idx] >= tau_s,
             "oracle": lambda Q, idx: Q.y[idx].astype(bool)}
    for name, mdl in (("logistic regression", make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))),
                      ("decision tree", DecisionTreeClassifier(max_depth=2, min_samples_leaf=10, random_state=0))):
        if len(set(T.y[tr])) < 2:
            plans[name] = (lambda c: lambda Q, idx: np.full(len(idx), c))(bool(T.y[tr][0]))
            continue
        mdl.fit(T.X[tr], T.y[tr])
        cut = pick_cutoff(T, tr, mdl.predict_proba(T.X[tr])[:, 1])
        plans[name] = (lambda m, c: lambda Q, idx: m.predict_proba(Q.X[idx])[:, 1] >= c)(mdl, cut)
    return plans


rows = []
SC2 = {k: SCENARIOS[k] for k in ("w1", "w5 cache")}
print("=== Part 1: task-grouped cross-validation within the exploration half")
for model in MODELS:
    items = load_items(model, "exploration")
    for crit in ("strict", "tests"):
        for sc, kw in SC2.items():
            T = Table(items, crit, kw)
            res = {p: [] for p in PLANS}
            ug = np.unique(T.task)
            for rep in range(REPS):
                perm = dict(zip(ug, np.random.default_rng(rep).permutation(len(ug))))
                groups = np.array([perm[t] for t in T.task])
                choice = {p: np.zeros(len(items), bool) for p in PLANS}
                for tr, te in GroupKFold(5).split(T.X, T.y, groups):
                    plans = fit_plans(T, tr, crit, kw)
                    for p in PLANS:
                        choice[p][te] = plans[p](T, te)
                for p in PLANS:
                    res[p].append(T.score(choice[p]))
            print(f"\n  {model} | {crit} | {sc} | {len(items)} items, search/replace best in hindsight for {T.y.sum()}")
            for p in PLANS:
                r = np.array(res[p])
                print(f"    {p:20s} cost x{r[:, 0].mean():.2f} (+/- {r[:, 0].std():.2f}) | success difference {100 * r[:, 1].mean():+.1f} points (+/- {100 * r[:, 1].std():.1f})")
                rows.append(dict(part="cross-validation", model=model, criterion=crit, scenario=sc, plan=p,
                                 ratio=r[:, 0].mean(), ratio_sd=r[:, 0].std(), diff=r[:, 1].mean(), diff_sd=r[:, 1].std()))

print("\n=== Part 2: plans fitted on the exploration half, applied to the confirmation half")
for model in ("14B", "7B"):
    E_items, C_items = load_items(model, "exploration"), load_items(model, "confirmation")
    boots = boot_samples(C_items, n=2000, seed=2)
    pos = {id(i): k for k, i in enumerate(C_items)}
    bidx = [np.array([pos[id(i)] for i in b]) for b in boots]
    for crit in ("strict", "tests"):
        for sc, kw in SC2.items():
            TE, TC = Table(E_items, crit, kw), Table(C_items, crit, kw)
            plans = fit_plans(TE, np.arange(len(E_items)), crit, kw)
            print(f"\n  {model} | {crit} | {sc} | {len(C_items)} items")
            for p in PLANS:
                choice = np.asarray(plans[p](TC, np.arange(len(C_items))), bool)
                r, d = TC.score(choice)
                bs = np.array([TC.score(choice[b], b) for b in bidx])
                print(f"    {p:20s} search/replace for {choice.sum():3d} | cost x{r:.2f} [{np.percentile(bs[:, 0], 2.5):.2f} ; {np.percentile(bs[:, 0], 97.5):.2f}]"
                      f" | success difference {100 * d:+.1f} points [{100 * np.percentile(bs[:, 1], 2.5):+.1f} ; {100 * np.percentile(bs[:, 1], 97.5):+.1f}]")
                rows.append(dict(part="confirmation", model=model, criterion=crit, scenario=sc, plan=p, n_sr=int(choice.sum()), ratio=r, diff=d,
                                 ratio_low=np.percentile(bs[:, 0], 2.5), ratio_high=np.percentile(bs[:, 0], 97.5),
                                 diff_low=np.percentile(bs[:, 1], 2.5), diff_high=np.percentile(bs[:, 1], 97.5)))

pd.DataFrame(rows).to_csv(ROOT + "/outputs/learned_router.csv", index=False)
