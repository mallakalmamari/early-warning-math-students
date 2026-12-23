"""Paired comparisons for the paper. Run after analysis.py.
The 20 test parts overlap, so the ordinary paired t interval is too narrow.
We use the corrected variance of Nadeau and Bengio (2003):
    var = (1/J + n_test/n_train) * s^2 ,  J = 20 splits, 19 degrees of freedom.
"""
import numpy as np, pandas as pd
from scipy import stats

def corrected(d, ratio=0.25):
    d = np.asarray(d, float); J = len(d); m = d.mean()
    se = np.sqrt((1 / J + ratio) * d.var(ddof=1))
    h = stats.t.ppf(.975, J - 1) * se
    return m, m - h, m + h, 2 * stats.t.sf(abs(m / se), J - 1), int((d > 0).sum())

s = pd.read_csv("results/splits.csv"); p = pd.read_csv("results/predictions.csv")
def col(data, info, model, policy, metric):
    q = s[(s.data == data) & (s["info"] == info) & (s.model == model) & (s.policy == policy)]
    return q.sort_values("seed")[metric].values
rows = []
def add(name, a, b):
    m, lo, hi, pv, w = corrected(a - b); rows.append(dict(comparison=name, diff=m, lo=lo, hi=hi, p=pv, wins=w))
for data in ["all", "nozero"]:
    base = col(data, "-", "Mean", "-", "rmse")
    for info in ["A", "A0"]:
        for m in ["OLS", "Ridge", "Forest"]:
            add(f"{data}: RMSE mean - {m} {info}", base, col(data, info, m, "fixed", "rmse"))
    for i in "ABC":
        add(f"{data}: RMSE Forest {i} without - with absences", col(data, i+"0", "Forest", "fixed", "rmse"), col(data, i, "Forest", "fixed", "rmse"))
        add(f"{data}: RMSE OLS - Ridge {i}", col(data, i, "OLS", "fixed", "rmse"), col(data, i, "Ridge", "fixed", "rmse"))
        add(f"{data}: RMSE Ridge - Forest {i}", col(data, i, "Ridge", "fixed", "rmse"), col(data, i, "Forest", "fixed", "rmse"))
    for i, r in zip("BC", ["G1<10", "G2<10"]):
        for m in ["OLS", "Ridge", "Forest"]:
            add(f"{data}: RMSE grade itself - {m} {i}", col(data, i, "Rule "+r, "rule", "rmse"), col(data, i, m, "fixed", "rmse"))
for i in ["A", "A0", "B", "C"]:
    for m in ["OLS", "Ridge", "Forest", "Logistic"]:
        add(f"all: F1 peeked - honest {m} {i}", col("all", i, m, "f1_peek", "f1"), col("all", i, m, "f1_train", "f1"))

# same number of flags as the simple rule: who catches more?
df = pd.read_csv("student-mat.csv", sep=";"); match = []
rule = {"A": df.failures >= 1, "A0": df.failures >= 1, "B": df.G1 < 10, "C": df.G2 < 10}
for (data, seed, info, m), g in p.groupby(["data", "seed", "info", "model"]):
    if info not in rule: continue
    fl = rule[info].loc[g.row].values; fail = (g.y < 10).values; k = fl.sum()
    risk = g.pred.values if m == "Logistic" else -g.pred.values
    top = np.zeros(len(g), bool); top[np.argsort(-risk, kind="stable")[:k]] = True
    match.append(dict(data=data, seed=seed, info=info, model=m, k=k, rule_catch=fl[fail].mean(), model_catch=top[fail].mean(),
                      rule_fa=(~fail)[fl].mean(), model_fa=(~fail)[top].mean()))
M = pd.DataFrame(match); M.to_csv("results/matched.csv", index=False)
for (data, info, m), g in M.groupby(["data", "info", "model"]):
    g = g.sort_values("seed"); add(f"{data}: matched catch {m} {info} - rule", g.model_catch.values, g.rule_catch.values)
C = pd.DataFrame(rows); C.to_csv("results/comparisons.csv", index=False)
if __name__ == "__main__":
    print(C.round(3).to_string()); print(M.groupby(["data", "info", "model"])[["k","rule_catch", "model_catch", "rule_fa", "model_fa"]].mean().round(3).to_string())
