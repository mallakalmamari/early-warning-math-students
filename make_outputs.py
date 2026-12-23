"""Draws the figures and writes the LaTeX tables. Run after compare.py."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from compare import corrected
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#8a8984", "axes.labelcolor": "#0b0b0b", "text.color": "#0b0b0b", "xtick.color": "#52514e",
    "ytick.color": "#52514e", "axes.linewidth": .7, "savefig.dpi": 300, "pdf.fonttype": 42})
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#8a8984"
df = pd.read_csv("student-mat.csv", sep=";"); s = pd.read_csv("results/splits.csv")
sw = pd.read_csv("results/sweep.csv"); p = pd.read_csv("results/predictions.csv")
def save(n): plt.savefig(f"figures/{n}.pdf", bbox_inches="tight"); plt.savefig(f"paper/figures/{n}.pdf", bbox_inches="tight"); plt.savefig(f"figures/{n}.png", bbox_inches="tight"); plt.close()

# Fig 1: data
f, ax = plt.subplots(1, 2, figsize=(6.6, 2.7), gridspec_kw={"wspace": .28})
c = df.G3.value_counts().reindex(range(21), fill_value=0)
ax[0].bar(c.index, c.values, width=.8, color=[ORANGE if g == 0 else BLUE for g in c.index])
ax[0].axvline(9.5, color="#52514e", lw=.8, ls="--"); ax[0].text(9.2, 61, "fail", ha="right"); ax[0].text(9.8, 61, "pass")
ax[0].annotate("38 zeros", (0, 38), (0.2, 41), ha="left"); ax[0].set(xlabel="Final grade G3", ylabel="Students", ylim=(0, 66), title="(a)")
rng = np.random.default_rng(0); z = df.G3 == 0
ax[1].scatter(df.absences[~z], df.G3[~z], s=9, color=BLUE, alpha=.55, lw=0, label="G3 above 0")
ax[1].scatter(df.absences[z] + rng.uniform(-1.4, 1.4, z.sum()), df.G3[z] + rng.uniform(-.5, .5, z.sum()), s=9, color=ORANGE, alpha=.8, lw=0, label="G3 = 0 (jittered)")
ax[1].set(xlabel="Absences recorded", ylabel="Final grade G3", title="(b)"); ax[1].legend(frameon=False, loc="lower right", bbox_to_anchor=(1, .12))
save("fig1_data")

# Fig 2: pipeline
f, ax = plt.subplots(figsize=(6.6, 2.75)); ax.set(xlim=(0, 100), ylim=(0, 42)); ax.axis("off")
def box(x, y, w, h, t, fc="#eef4fc", ec=BLUE):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=fc, ec=ec, lw=.9)); ax.text(x+w/2, y+h/2, t, ha="center", va="center", fontsize=5.7, linespacing=1.45)
def arr(a, b): ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", color="#52514e", lw=.9))
box(0, 15, 14, 12, "student-mat.csv\n395 students\n33 columns"); box(18, 15, 14, 12, "Recode answers\nStages A, B, C\nwith and without\nabsences"); box(36, 15, 13, 12, "Random split\n80% / 20%\n(20 seeds)")
box(54, 23, 27, 18, "LEARNING PART (316)\n5-fold CV inside:\nscale, tune, choose cut-off\nthen refit on all 316"); box(54, 1, 27, 12, "TEST PART (79)\nuntouched until the end", "#fdf0ea", ORANGE)
box(86, 13, 14, 16, "Error, AUC,\ncatch rate,\nfalse alarms\nvs. simple rule", "#f4f4f2", GREY)
arr((14, 21), (18, 21)); arr((32, 21), (36, 21)); arr((49, 23), (54, 30)); arr((49, 19), (54, 8)); arr((81, 30), (86, 24)); arr((81, 8), (86, 17))
save("fig2_pipeline")

# Fig 3: trade-off curves
f, ax = plt.subplots(1, 3, figsize=(6.8, 2.75), sharey=True, gridspec_kw={"wspace": .1})
R = {"A0": "Rule failures>=1", "B": "Rule G1<10", "C": "Rule G2<10"}
T = {"A0": "Stage A, no absences", "B": "Stage B (+ G1)", "C": "Stage C (+ G1, G2)"}
for a, i in zip(ax, R):
    for m, col, ls in [("Ridge", BLUE, "-"), ("Forest", AQUA, "-"), ("Logistic", GREY, "--")]:
        q = sw[(sw.data == "all") & (sw["info"] == i) & (sw.model == m)].groupby("cut")[["flagged", "catch"]].mean().sort_values("flagged")
        a.plot(100*q.flagged, 100*q["catch"], color=col, ls=ls, lw=1.8, label={"Ridge": "Ridge regression", "Forest": "Random forest", "Logistic": "Logistic regression"}[m])
    r = s[(s.data == "all") & (s.model == R[i])]
    a.plot(100*r.flagged.mean(), 100*r["catch"].mean(), "D", ms=7, color=ORANGE, mec="white", mew=1, label="One-line rule", zorder=5)
    a.plot([0, 100], [0, 100], color="#c9c8c3", lw=.8, zorder=0); a.set(title=T[i], xlim=(0, 100), ylim=(0, 102), xlabel="Students flagged (%)", xticks=[0, 25, 50, 75]); a.title.set_fontsize(8.5)
ax[0].set_ylabel("Failing students caught (%)"); f.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(.5, -.13))
save("fig3_tradeoff")

# Fig 4: absences ablation
f, ax = plt.subplots(1, 2, figsize=(6.6, 2.6), gridspec_kw={"wspace": .25})
for a, d, t in zip(ax, ["all", "nozero"], ["(a) All 395 students", "(b) Without the 38 zero grades"]):
    for k, (m, n) in enumerate([("OLS", "Least squares"), ("Ridge", "Ridge"), ("Forest", "Random forest")]):
        g = lambda i: s[(s.data == d) & (s["info"] == i) & (s.model == m) & (s.policy == "fixed")].rmse.mean()
        for off, i, col in [(-.19, "A", BLUE), (.19, "A0", AQUA)]:
            a.bar(k+off, g(i), .34, color=col, label={"A": "with absences", "A0": "without absences"}[i] if k == 0 else None); a.text(k+off, g(i)-.3, f"{g(i):.2f}", ha="center", fontsize=7.5, color="white" if i == "A" else "#0b0b0b")
    b = s[(s.data == d) & (s.model == "Mean")].rmse.mean(); a.axhline(b, color=ORANGE, lw=1.4, ls="--"); a.text(2.45, b+.06, f"class average {b:.2f}", ha="right", fontsize=7.5)
    a.set_xticks(range(3), ["Least squares", "Ridge", "Random forest"]); a.set(title=t, ylim=(0, 5.2), ylabel="RMSE (grade points)" if d == "all" else "")
h, l = ax[0].get_legend_handles_labels(); f.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(.5, -.09)); save("fig4_absences")

# ---- tables
pm = lambda x, k=2, sc=1: f"{sc*np.nanmean(x):.{k}f} $\\pm$ {sc*np.nanstd(x, ddof=1):.{k}f}".replace("-0", "$-$0")
def sel(d, i, m, pol): return s[(s.data == d) & (s["info"] == i) & (s.model == m) & (s.policy == pol)]
NM = {"OLS": "Least squares", "Ridge": "Ridge", "Forest": "Random forest", "Logistic": "Logistic"}
L = [f"-- & Class average & {pm(sel('all','-','Mean','-').rmse)} & {pm(sel('all','-','Mean','-').mae)} & {pm(sel('all','-','Mean','-').r2)} & {pm(sel('nozero','-','Mean','-').rmse)} \\\\", "\\midrule"]
for i, t in [("A0", "A, no absences"), ("A", "A"), ("B", "B"), ("C", "C")]:
    if i in "BC":
        r = {"B": "G1", "C": "G2"}[i]; q, w = sel("all", i, f"Rule {r}<10", "rule"), sel("nozero", i, f"Rule {r}<10", "rule")
        L.append(f"{t} & {r} used as the prediction & {pm(q.rmse)} & {pm(q.mae)} & {pm(q.r2)} & {pm(w.rmse)} \\\\"); t = ""
    for m in ["OLS", "Ridge", "Forest"]:
        q, w = sel("all", i, m, "fixed"), sel("nozero", i, m, "fixed"); L.append(f"{t} & {NM[m]} & {pm(q.rmse)} & {pm(q.mae)} & {pm(q.r2)} & {pm(w.rmse)} \\\\"); t = ""
    if i != "C": L.append("\\midrule")
open("paper/tab_error.tex", "w").write("\n".join(L + ["\\bottomrule"]))
L = []
for i, t, r in [("A0", "A, no absences", "failures>=1"), ("B", "B", "G1<10"), ("C", "C", "G2<10")]:
    q = s[(s.data == "all") & (s.model == "Rule "+r)]; lab = {"failures>=1": "Rule: any past failure", "G1<10": "Rule: G1 below 10", "G2<10": "Rule: G2 below 10"}[r]
    f_ = lambda q: f"{q.auc.mean():.2f} & {pm(q['catch'],0,100)} & {pm(q.false_alarm,0,100)} & {pm(q.flagged,0,100)} & {pm(q.f1)} \\\\"
    L.append(f"{t} & {lab} & -- & " + f_(q))
    for m in ["Ridge", "Forest", "Logistic"]:
        for pol, n in [("fixed", "0.5" if m == "Logistic" else "10"), ("target80", "learned")]: L.append(f" & {NM[m]} & {n} & " + f_(sel("all", i, m, pol)))
    if i != "C": L.append("\\midrule")
open("paper/tab_warn.tex", "w").write("\n".join(L + ["\\bottomrule"]))
M = pd.read_csv("results/matched.csv"); L = []
for i, t in [("A0", "A (any past failure)"), ("B", "B (G1 below 10)"), ("C", "C (G2 below 10)")]:
    for m in NM:
        g = M[(M.data == "all") & (M["info"] == i) & (M.model == m)].sort_values("seed"); d, lo, hi, pv, w = corrected(100*(g.model_catch-g.rule_catch).values)
        L.append(f"{t} & {NM[m]} & {g.k.mean():.1f} & {100*g.rule_catch.mean():.1f} & {100*g.model_catch.mean():.1f} & ${d:+.1f}$ [${lo:+.1f}$, ${hi:+.1f}$] & {w}/20 \\\\"); t = ""
    if i != "C": L.append("\\midrule")
open("paper/tab_match.tex", "w").write("\n".join(L + ["\\bottomrule"]))
L = []
for i, t in [("A0", "A, no absences"), ("A", "A"), ("B", "B"), ("C", "C")]:
    for m in ["OLS", "Forest"]:
        a, t8, n, n8 = sel("all", i, m, "fixed"), sel("all", i, m, "target80"), sel("nozero", i, m, "fixed"), sel("nozero", i, m, "target80"); P = lambda x: f"{100*x.mean():.0f}"
        L.append(f"{t} & {NM[m]} & {P(a.catch_zero)} & {P(a.catch_low)} & {P(n['catch'])} & {P(n.false_alarm)} & {P(n8['catch'])} & {P(n8.false_alarm)} \\\\"); t = ""
open("paper/tab_zero.tex", "w").write("\n".join(L + ["\\bottomrule"]))
# error analysis: forest, stage A without absences, learned cut-off
q = p[(p.data == "all") & (p["info"] == "A0") & (p.model == "Forest")].merge(df[["failures", "sex"]], left_on="row", right_index=True)
q["fail"] = q.y < 10; q["past"] = q.failures > 0
E = pd.concat([q.groupby(["fail", "past"]).flag.agg(["mean", "size"]), q.groupby(["fail", "sex"]).flag.agg(["mean", "size"])]); E.to_csv("results/error_groups.csv"); print(E)
