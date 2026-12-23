"""Early warning for mathematics students: full analysis for the final report.

Mallak Almamari, COMP6601, Sultan Qaboos University.
Run:  python analysis.py            (about 10-20 minutes on two cores)
Reads student-mat.csv (UCI dataset 320) and writes CSV files to results/.

Rule followed everywhere: the 20% test part of a split is used once, at the
end. Scaling, tuning and the choice of the cut-off use the 80% learning part.
"""
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

SEEDS = range(20)                 # 20 random 80/20 splits
PASS = 10                         # a student fails if G3 < 10
TARGET = 0.80                     # wanted catch rate on the learning part
CUTS = np.arange(6, 14.01, 0.25)  # candidate cut-offs on the predicted grade
PCUTS = np.arange(0.02, 0.981, 0.01)  # candidate cut-offs on P(fail)
ALPHAS = 10.0 ** np.arange(-1, 4.01, 0.5)   # ridge penalties
LEAVES = [1, 3, 5, 10, 20]                  # random-forest leaf sizes
CS = 10.0 ** np.arange(-4, 1.01, 0.5)       # logistic penalties (1/strength)

# ---------------------------------------------------------------- data
def load(path="student-mat.csv"):
    return pd.read_csv(path, sep=";")          # the file uses semicolons

def features(d, name):
    """A = background, habits, absences; B = A + G1; C = A + G1 + G2.
    A0, B0, C0 are the same without the absences column."""
    X = pd.get_dummies(d.drop(columns=["G1", "G2", "G3"]), drop_first=True).astype(float)
    if name.endswith("0"): X = X.drop(columns="absences")
    if name[0] in "BC": X["G1"] = d.G1.values
    if name[0] == "C":  X["G2"] = d.G2.values
    return X

# -------------------------------------------------------------- models
def scale(Xtr, Xte):
    mu, sd = Xtr.mean(0), Xtr.std(0); sd[sd == 0] = 1
    return (Xtr - mu) / sd, (Xte - mu) / sd

def ols(Xtr, ytr, Xte, _):
    A, B = scale(Xtr, Xte)
    w = np.linalg.lstsq(np.c_[np.ones(len(A)), A], ytr, rcond=None)[0]
    return np.c_[np.ones(len(B)), B] @ w

def ridge(Xtr, ytr, Xte, alpha):
    """Closed form: w = (Z'Z + alpha I)^-1 Z'(y - mean); mean not penalised."""
    A, B = scale(Xtr, Xte); m = ytr.mean()
    w = np.linalg.solve(A.T @ A + alpha * np.eye(A.shape[1]), A.T @ (ytr - m))
    return m + B @ w

def forest(Xtr, ytr, Xte, leaf):
    f = RandomForestRegressor(300, min_samples_leaf=leaf, max_features=1/3, random_state=0)
    return f.fit(Xtr, ytr).predict(Xte)

def logistic(Xtr, ytr, Xte, C):
    A, B = scale(Xtr, Xte)
    return LogisticRegression(C=C, max_iter=5000).fit(A, ytr < PASS).predict_proba(B)[:, 1]

MODELS = {"OLS": (ols, [None]), "Ridge": (ridge, ALPHAS),
          "Forest": (forest, LEAVES), "Logistic": (logistic, CS)}

# ---------------------------------------------------- inner validation
def folds(n, seed, k=5):
    return np.array_split(np.random.default_rng(1000 + seed).permutation(n), k)

def tune(name, X, y, seed):
    """5-fold CV inside the learning part. Returns the best setting and the
    out-of-fold predictions made with it."""
    f, grid = MODELS[name]; best = (np.inf, None, None)
    for g in grid:
        oof = np.zeros(len(y))
        for va in folds(len(y), seed):
            tr = np.setdiff1d(np.arange(len(y)), va)
            oof[va] = f(X[tr], y[tr], X[va], g)
        if name == "Logistic":
            p = np.clip(oof, 1e-6, 1 - 1e-6); t = y < PASS
            loss = -np.mean(np.where(t, np.log(p), np.log(1 - p)))
        else: loss = np.mean((y - oof) ** 2)
        if loss < best[0]: best = (loss, g, oof)
    return best[1], best[2]

def flags(name, pred, cut):
    return pred >= cut if name == "Logistic" else pred < cut

def choose_cut(name, oof, fail):
    """Strictest cut-off that still catches TARGET of the failing students."""
    grid = PCUTS[::-1] if name == "Logistic" else CUTS
    for c in grid:
        if flags(name, oof, c)[fail].mean() >= TARGET: return c
    return grid[-1]

def f1(flag, fail):
    tp = (flag & fail).sum(); return 2 * tp / max(flag.sum() + fail.sum(), 1)

def warn(flag, y):
    fail = y < PASS; zero = y == 0; low = fail & ~zero
    part = lambda m: flag[m].mean() if m.any() else np.nan
    return dict(catch=part(fail), false_alarm=(~fail)[flag].mean() if flag.any() else np.nan,
                flagged=flag.mean(), f1=f1(flag, fail), catch_zero=part(zero),
                catch_low=part(low), fpr=part(~fail))

# ------------------------------------------------------ one outer split
def one_split(d, tag, s):
    y = d.G3.values.astype(float); n = len(y)
    idx = np.random.default_rng(s).permutation(n); tr, te = idx[:int(.8*n)], idx[int(.8*n):]
    ytr, yte = y[tr], y[te]; fail = yte < PASS
    err = lambda p: dict(rmse=np.sqrt(np.mean((yte-p)**2)), mae=np.abs(yte-p).mean(),
                         r2=1-((yte-p)**2).sum()/((yte-yte.mean())**2).sum())
    out, sweep, preds = [], [], []
    base = dict(data=tag, seed=s)
    out.append({**base, "info": "-", "model": "Mean", "policy": "-", **err(np.full(len(te), ytr.mean()))})
    # simple rules a teacher could use, and the grade itself as the prediction
    rules = {"failures>=1": ("A", d.failures.values >= 1), "G1<10": ("B", d.G1.values < 10),
             "G2<10": ("C", d.G2.values < 10)}
    for r, (info, fl) in rules.items():
        e = {} if info == "A" else err(d["G1" if info == "B" else "G2"].values[te].astype(float))
        score = {"A": d.failures, "B": -d.G1, "C": -d.G2}[info].values[te]
        out.append({**base, "info": info, "model": "Rule " + r, "policy": "rule",
                    "auc": roc_auc_score(fail, score), **e, **warn(fl[te], yte)})
    for info in ["A", "A0", "B", "B0", "C", "C0"]:
        X = features(d, info).values
        for m, (f, _) in MODELS.items():
            g, oof = tune(m, X[tr], ytr, s)
            p = f(X[tr], ytr, X[te], g)
            common = {**base, "info": info, "model": m, "param": g,
                      "auc": roc_auc_score(fail, p if m == "Logistic" else -p)}
            if m != "Logistic": common.update(err(p))
            fixed = 0.5 if m == "Logistic" else PASS
            cut = choose_cut(m, oof, ytr < PASS)
            grid = PCUTS if m == "Logistic" else CUTS
            cin = max(grid, key=lambda c: f1(flags(m, oof, c), ytr < PASS))
            ctest = max(grid, key=lambda c: f1(flags(m, p, c), fail))  # the mistake, measured
            for pol, c in [("fixed", fixed), ("target80", cut), ("f1_train", cin), ("f1_peek", ctest)]:
                out.append({**common, "policy": pol, "cut": c, **warn(flags(m, p, c), yte)})
            for c in grid: sweep.append({**base, "info": info, "model": m, "cut": c, **warn(flags(m, p, c), yte)})
            preds.append(pd.DataFrame({**base, "info": info, "model": m, "row": d.index[te], "y": yte,
                                       "pred": p, "flag": flags(m, p, cut)}))
    return out, sweep, preds

if __name__ == "__main__":
    df = load()
    jobs = [(d, t, s) for t, d in [("all", df), ("nozero", df[df.G3 > 0])] for s in SEEDS]
    R = Parallel(n_jobs=-1, verbose=5)(delayed(one_split)(*j) for j in jobs)
    pd.DataFrame(sum((r[0] for r in R), [])).to_csv("results/splits.csv", index=False)
    pd.DataFrame(sum((r[1] for r in R), [])).to_csv("results/sweep.csv", index=False)
    pd.concat(sum((r[2] for r in R), [])).to_csv("results/predictions.csv", index=False)
