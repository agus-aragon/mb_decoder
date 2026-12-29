# %%
# Final models: performance per held-out subject (LOSO) and statistics.
# Metrics from each model's _fold_predictions.csv (same for every model):
#   AUC: from P(Blank); BA: from the prediction (P(Blank) > 0.5)
#   calibrate = True: before BA, every model's P(Blank) is recalibrated like
#   the ensemble (1-input logistic regression, balanced, fitted on the other
#   45 subjects), so 0.5 is a neutral threshold for every model. AUC unchanged.
#   per TR, and per trial (mean P(Blank) of the trial's TRs)
# Statistics (one value per subject, 46 subjects), Holm over the models / pairs:
#   wilcoxon       vs chance: signed-rank vs 0.5 (one-sided)
#                  between models: paired, two-sided
#   nadeau_bengio  corrected resampled t-test (Nadeau & Bengio, 2003;
#                  preregistered): t = mean(d) / sqrt((1/J + n_test/n_train) *
#                  var(d)), J = 46 folds, df = J - 1, n_test/n_train = mean
#                  over folds (TRs or trials). d per subject: model - dummy
#                  (one-sided) or model 1 - model 2 (two-sided)
#   test = which one gives the stars / brackets in the figures (both in tables)
# Run in the mb_decoder env (matplotlib).
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, t as t_dist
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from sklearn.linear_model import LogisticRegression

target = 'BlankvsMS'
window = '-10-0'
models = [  # (label, model, features, color)
    ('A  IPC higher-order', 'logithc', 'IPCnoLowOrdernoGSR', '#257de0'),
    ('B  Ensemble', 'ensemble', 'IPCnoLowOrdernoGSR_DISTANCESLOSO_GSbrain', '#6a4ce2'),
    ('C  Distances + GS', 'logithc', 'DISTANCESLOSO_GSbrain', '#00b894'),
]
dummy = ('chance (dummy)', 'dummy_stratified', 'GSbrain', '#9c9c9c')
test = 'nadeau_bengio'  # 'nadeau_bengio' (preregistered) or 'wilcoxon'
calibrate = True  # same threshold meaning for every model (needed to compare BA)
save = False

data_path = Path("/data/project/mb_decoder/output/03_analysis/decoder/cv_loso")
out_path = data_path.parent / "comparison" / "final_models"
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False})


def per_subject(model, features):
    """AUC and BA of each held-out subject, per TR and per trial."""
    f = data_path / f"model-{model}_target-{target}_window-{window}_features-{features}_fold_predictions.csv"
    d = pd.read_csv(f, sep=";", index_col=0)
    d = d.rename(columns={"proba_repeat0_p1": "p"})
    d["p_ba"] = d["p"]
    if calibrate and model != dummy[1]:
        x = np.log(d[["p"]].clip(1e-6, 1 - 1e-6) / (1 - d[["p"]].clip(1e-6, 1 - 1e-6)))
        for s in d["subject"].unique():
            test = d["subject"] == s
            cal = LogisticRegression(class_weight="balanced").fit(x[~test], d.loc[~test, "target"])
            d.loc[test, "p_ba"] = cal.predict_proba(x[test])[:, 1]
    d["pred"] = (d["p_ba"] > 0.5).astype(int)
    trial = d.groupby(["subject", "n_trial"], as_index=False).agg(
        target=("target", "first"), p=("p", "mean"), p_ba=("p_ba", "mean"))
    trial["pred"] = (trial["p_ba"] > 0.5).astype(int)
    out = {}
    for level, t in [("TR", d), ("trial", trial)]:
        g = t.groupby("subject")
        two = g["target"].nunique() == 2
        out[f"AUC {level}"] = g[["target", "p"]].apply(lambda x: roc_auc_score(x["target"], x["p"])).where(two)
        out[f"BA {level}"] = g[["target", "pred"]].apply(lambda x: balanced_accuracy_score(x["target"], x["pred"])).where(two)
        out[f"n {level}"] = g.size()
    return pd.DataFrame(out)


def nadeau_bengio(d, ratio, alternative="two-sided"):
    """Corrected resampled t-test of the per-fold differences d."""
    d = np.asarray(d, float)
    J = len(d)
    t = d.mean() / np.sqrt((1 / J + ratio) * d.var(ddof=1))
    if alternative == "greater":
        return t_dist.sf(t, J - 1)
    return 2 * t_dist.sf(abs(t), J - 1)


def holm(p):
    """Holm-Bonferroni adjusted p-values."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    adj[order] = np.minimum(1, np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p)))))
    return adj


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"


# %%
# 1) Metrics per subject
labels = [m[0] for m in models]
colors = {m[0]: m[3] for m in [*models, dummy]}
scores = {lab: per_subject(model, feat) for lab, model, feat, _ in [*models, dummy]}
metrics = [c for c in scores[labels[0]].columns if not c.startswith("n ")]
# n_test / n_train of every fold (TRs or trials), for the Nadeau-Bengio test
ratio = {}
for level in ["TR", "trial"]:
    n = scores[labels[0]][f"n {level}"]
    ratio[level] = (n / (n.sum() - n)).mean()

# %%
# 2) Statistics
chance_rows, pair_rows = [], []
for metric in metrics:
    r = ratio[metric.split()[1]]
    v = pd.DataFrame({lab: scores[lab][metric] for lab in [*labels, dummy[0]]})
    pw = [wilcoxon(v[lab].dropna() - 0.5, alternative="greater").pvalue for lab in labels]
    pn = [nadeau_bengio((v[lab] - v[dummy[0]]).dropna(), r, "greater") for lab in labels]
    for lab, a, b, c, e in zip(labels, pw, holm(pw), pn, holm(pn)):
        x = v[lab].dropna()
        chance_rows.append({"metric": metric, "model": lab, "mean": x.mean(), "sd": x.std(),
                            "n>0.5": int((x > 0.5).sum()), "n": len(x),
                            "p_wilcoxon": a, "p_wilcoxon_holm": b, "p_nadeau_bengio": c,
                            "p_nadeau_bengio_holm": e})
    pairs = list(combinations(labels, 2))
    pw = [wilcoxon(*v[[a, b]].dropna().T.values).pvalue for a, b in pairs]
    pn = [nadeau_bengio((v[a] - v[b]).dropna(), r) for a, b in pairs]
    for (a, b), w1, w2, n1, n2 in zip(pairs, pw, holm(pw), pn, holm(pn)):
        x = v[[a, b]].dropna()
        pair_rows.append({"metric": metric, "model_1": a, "model_2": b, "mean_diff": (x[a] - x[b]).mean(),
                          "p_wilcoxon": w1, "p_wilcoxon_holm": w2, "p_nadeau_bengio": n1,
                          "p_nadeau_bengio_holm": n2})
vs_chance = pd.DataFrame(chance_rows)
between = pd.DataFrame(pair_rows)
pd.set_option("display.width", 200)
print(vs_chance.round(4).to_string(index=False))
print(between.round(4).to_string(index=False))

# %%
# 3) Figures: one for AUC, one for BA (per TR | per trial)
# If collect_permutations.py saved its null (same out_path), the AUC panels
# also show each model's permutation null (grey violin: mean AUC over subjects
# of every permutation) and the permutation p-value.
rng = np.random.default_rng(0)
null_file = out_path / f"permutations_null_{target}.csv"
null = pd.read_csv(null_file, sep=";") if null_file.exists() else None


def panel(ax, metric):
    cols = [*labels, dummy[0]]
    v = pd.DataFrame({lab: scores[lab][metric] for lab in cols})
    jit = rng.uniform(-0.12, 0.12, len(v))
    for i in range(len(v)):  # same subject across the models
        ax.plot(np.arange(len(labels)) + jit[i], v.iloc[i][labels], color=GRID, lw=0.7, zorder=1)
    for x, lab in enumerate(cols):
        c, y = colors[lab], v[lab]
        ax.boxplot(y.dropna(), positions=[x], widths=0.5, showfliers=False, patch_artist=True,
                   boxprops=dict(facecolor=c, alpha=0.15, edgecolor=c), medianprops=dict(color=c, lw=1.5),
                   whiskerprops=dict(color=c), capprops=dict(color=c))
        ax.scatter(x + jit, y, s=16, color=c, edgecolor="white", lw=0.4, zorder=3)
        ax.plot(x, y.mean(), "D", ms=9, color=c, mec=INK, mew=1.2, zorder=5)
        ax.text(x + 0.3, y.mean(), f"{y.mean():.3f}", va="center", fontsize=10, weight="bold", color=INK)
    top = np.nanmax(v.values)
    has_null = null is not None and metric in null.columns
    # vs chance (and permutation null)
    for x, lab in enumerate(labels):
        r = vs_chance[(vs_chance.metric == metric) & (vs_chance.model == lab)].iloc[0]
        txt = f"{stars(r[f'p_{test}_holm'])}\n{int(r['n>0.5'])}/{r.n} > 0.5"
        if has_null:
            nv = null.loc[null.model == lab, metric].dropna()
            vp = ax.violinplot(nv, positions=[x - 0.38], widths=0.16, showextrema=False)
            for b in vp["bodies"]:
                b.set_facecolor("#9c9c9c")
                b.set_alpha(0.8)
            p_perm = (1 + (nv >= v[lab].mean()).sum()) / (1 + len(nv))
            txt += f"\nperm p = {p_perm:.3f}"
        ax.text(x, top + 0.02, txt, ha="center", va="bottom", fontsize=9, color=INK)
    # between models
    y0, step = top + (0.16 if has_null else 0.11), 0.055
    for k, (a, b) in enumerate([(0, 1), (1, 2), (0, 2)]):
        r = between[(between.metric == metric) & (between.model_1 == labels[min(a, b)])
                    & (between.model_2 == labels[max(a, b)])].iloc[0]
        y = y0 + k * step
        ax.plot([a, a, b, b], [y - 0.012, y, y, y - 0.012], color=INK_2, lw=1)
        ax.text((a + b) / 2, y + 0.004, f"{stars(r[f'p_{test}_holm'])} (p = {r[f'p_{test}_holm']:.3f})", ha="center",
                va="bottom", fontsize=8.5, color=INK_2)
    ax.axhline(0.5, color=INK_2, ls=(0, (4, 3)), lw=1.2, zorder=0)
    ax.set_xticks(range(len(cols)), [c.replace("  ", "\n") for c in cols], fontsize=10)
    ax.set_ylim(min(0.2, np.nanmin(v.values) - 0.03), y0 + 3 * step + 0.02)
    ax.set_yticks(np.arange(0.1, 1.01, 0.1).round(1))  # no ticks above 1
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.set_title(f"per {metric.split()[1]}", loc="left")


for name, ylabel in [("AUC", "ROC AUC of each held-out subject"),
                     ("BA", "Balanced accuracy of each held-out subject")]:
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.2), sharey=True)
    for ax, level in zip(axes, ["TR", "trial"]):
        panel(ax, f"{name} {level}")
    axes[0].set_ylabel(ylabel)
    fig.suptitle(f"{target.replace('vs', ' vs ')}, LOSO (46 held-out subjects)", x=0.01, ha="left", fontsize=13)
    test_txt = ("Above each model: Nadeau-Bengio corrected t-test vs the dummy (one-sided); brackets: "
                "Nadeau-Bengio between models (two-sided)." if test == "nadeau_bengio" else
                "Above each model: Wilcoxon vs 0.5 (one-sided); brackets: paired Wilcoxon (two-sided).")
    fig.text(0.01, 0.0, "Dots: subjects (grey lines: same subject). Diamond: mean. " + test_txt
             + " Holm-corrected. * p<.05, ** p<.01, *** p<.001."
             + (f" Grey violin: mean AUC of {null.seed.nunique()} label permutations (perm p)."
                if null is not None and name == "AUC" else "")
             + (" BA: P(Blank) > 0.5" + (", every model calibrated on the other subjects." if calibrate else ".")
                if name == "BA" else ""), fontsize=9, color=INK_2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    if save:
        out_path.mkdir(parents=True, exist_ok=True)
        for ext in ["png", "pdf"]:
            fig.savefig(out_path / f"final_models_{name}_{target}.{ext}", bbox_inches="tight")
    plt.show()

if save:
    vs_chance.to_csv(out_path / f"final_models_vs_chance_{target}.csv", sep=";", index=False)
    between.to_csv(out_path / f"final_models_between_{target}.csv", sep=";", index=False)
