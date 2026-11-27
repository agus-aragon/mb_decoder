# %%
"""Slide figures: the current picture of the decoder results.

One figure per message, the conclusion as the title (window -10..0 s):

1) Feature families: every feature set decodes only slightly above chance
   (gsridge, one row per TR, Blank vs MS, kfold)
2) Schemes: aggregating the TRs of a trial or MIL doesn't help
   (gsridge on IPC noLowOrder and BOLD, Blank vs MS, kfold)
3) Subject identity: part of the kfold signal is who the subject is
   (logithc with / without --confounds subject, + the SUBJECT-only model)
4) LOSO: the signal generalizes to new people, weak but significant
   (one dot per held-out subject, p vs chance, both contrasts)
5) Model: nonlinear models don't beat a linear one (LOSO, one row per trial)
6) Conclusions and next steps (text)

Run cell by cell (VS Code interactive window) in junifer_env. With
SAVE = True every figure is written (.png and .pdf) to OUT_PATH.
Mean ± SD are over the outer folds (25 kfold folds, 46 LOSO subjects).
"""
import re
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

DATA_PATH = Path("/data/project/mb_decoder/output/03_analysis/decoder")
WINDOW = "-10-0"
SINCE = "2026-11-23"  # runs of this week (the SUBJECT-only run is older)
XLIM = (0, 1)  # AUC axis of the dot plots (whole range)
SAVE = False
OUT_PATH = DATA_PATH / "comparison" / "slides"

# Reference categorical palette (fixed order) and inks
C1, C2, C3, C4 = "#257de0", "#f47230", "#00b894", "#6a4ce2"
CHANCE_C, INK, INK_2, GRID = "#9c9c9c", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": INK_2, "axes.labelcolor": INK, "xtick.color": INK_2,
    "ytick.color": INK, "axes.titlelocation": "left", "axes.titlesize": 13,
    "legend.frameon": False, "figure.facecolor": "white",
})

NAME_RE = re.compile(
    r"^model-(?P<model>.+?)_target-(?P<target>[^_]+)"
    r"_window-(?P<window>-?\d+--?\d+)"
    r"_features-(?P<features>.+?)"
    r"(?:_dimred-(?P<dimred>sfm_lasso|[^_]+))?"
    r"(?:_agg-(?P<agg>[^_]+))?"
    r"(?:_confounds-(?P<confounds>[^_]+))?"
    r"(?:_mil-(?P<mil>[^_]+))?"
    r"(?P<thr>_thr-tuned)?_scores\.csv$"
)


def load(cv, since=SINCE):
    """All runs of a CV scheme: one row per run with its fold AUC / BA."""
    rows = []
    t0 = pd.Timestamp(since) if since else None
    for path in sorted((DATA_PATH / f"cv_{cv}").glob("*_scores.csv")):
        m = NAME_RE.match(path.name)
        if m is None or m["window"] != WINDOW or m["thr"]:
            continue
        if t0 is not None and pd.Timestamp(path.stat().st_mtime, unit="s") < t0:
            continue
        s = pd.read_csv(path, sep=";")
        if "test_roc_auc" not in s:
            continue
        scheme = ("trial " + m["agg"] if m["agg"] else
                  "MIL " + m["mil"] if m["mil"] else
                  "MIL instance" if m["model"].startswith("mil") else "TR")
        if m["dimred"]:
            scheme += " + " + m["dimred"]
        rows.append({**m.groupdict(), "scheme": scheme,
                     "confounds": m["confounds"] or "none", "path": path,
                     "auc": s["test_roc_auc"].to_numpy(),
                     "ba": s["test_balanced_accuracy"].to_numpy()})
    return pd.DataFrame(rows)


def pick(runs, **kw):
    """The single run matching all the given columns (None if absent)."""
    r = runs
    for k, v in kw.items():
        r = r[r[k] == v]
    return r.iloc[0] if len(r) else None


def subject_auc(run):
    """LOSO: test AUC of each held-out subject, indexed by subject."""
    s = pd.read_csv(run["path"], sep=";")
    pred = pd.read_csv(str(run["path"]).replace("_scores", "_fold_predictions"),
                       sep=";", usecols=["subject", "fold"])
    subj = pred.drop_duplicates("fold").set_index("fold")["subject"]
    return pd.Series(s["test_roc_auc"].to_numpy(),
                     index=subj.loc[s["fold"]].to_numpy())


def dot_rows(ax, rows, xlim=XLIM):
    """Dot = mean AUC, line = ± SD, value on the right. rows: list of
    (label, auc array, color), drawn top to bottom."""
    n = len(rows)
    for i, (label, auc, color) in enumerate(rows):
        y = n - 1 - i
        m, sd = np.nanmean(auc), np.nanstd(auc, ddof=1)
        ax.plot([m - sd, m + sd], [y, y], color=color, lw=2.5,
                solid_capstyle="round")
        ax.plot(m, y, "o", ms=9, color=color, mec="white", mew=1.2, zorder=3)
        ax.text(m + sd + 0.012, y, f"{m:.3f}", va="center", fontsize=10,
                color=INK)
    ax.set_yticks(range(n), [r[0] for r in rows][::-1], fontsize=10)
    ax.set_ylim(-0.7, n - 0.3)
    ax.set_xlim(*xlim)
    ax.axvline(0.5, color=INK_2, ls=(0, (4, 3)), lw=1.2, zorder=0)
    ax.xaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.set_xlabel("ROC AUC (mean ± SD over folds)")


def legend(ax, items, ncol=4):
    ax.legend(handles=[plt.Line2D([], [], marker="o", lw=2.5, ms=8, color=c,
                                  label=l) for l, c in items],
              loc="lower left", bbox_to_anchor=(0, 1.0), ncol=ncol,
              fontsize=10, borderaxespad=0.2)


def finish(fig, name, note=None):
    bottom = 0
    if note:
        lines = textwrap.wrap(note, 140)
        fig.text(0.01, 0.005, "\n".join(lines), fontsize=9, color=INK_2,
                 va="bottom")
        bottom = 0.035 * len(lines) + 0.01
    fig.tight_layout(rect=(0, bottom, 1, 1))
    if SAVE:
        OUT_PATH.mkdir(parents=True, exist_ok=True)
        for ext in ["png", "pdf"]:
            fig.savefig(OUT_PATH / f"{name}.{ext}", bbox_inches="tight")
    plt.show()


# %%
kfold = load("kfold")
loso = load("loso")
print(f"{len(kfold)} kfold and {len(loso)} LOSO runs since {SINCE}")

# %%
################################################
# 1) Feature families (gsridge, TR, Blank vs MS)
################################################
FAMILIES = [  # (label, features as in the file names), best first after sort
    ("IPC noLowOrder (no GSR)", "IPCnoLowOrdernoGSR"),
    ("IPC noLowOrder (GSR)", "IPCnoLowOrder"),
    ("BOLD atlas (116)", "BOLD"),
    ("BOLD spheres (42)", "BOLDspheres"),
    ("dFC 20 s sliding", "dFC20noLowOrder"),
    ("dFC 15 s static", "dFC15staticnoLowOrder"),
    ("Distances", "DISTANCES_distance"),
    ("Distances + GS", "DISTANCES_distance_GSbrain"),
    ("RSS (global co-fluctuation)", "RSS"),
    ("Graph (efficiency, modularity, density)",
     "GRAPHipc_EFFICIENCYWEIP02_GRAPHipc_COMMUNITYLOUVAIN_GRAPHipc_DENSITYUNDSIGN"),
]
rows = []
for label, feat in FAMILIES:
    r = pick(kfold, target="BlankvsMS", model="gsridge", features=feat,
             scheme="TR", confounds="none")
    if r is not None:
        rows.append((label, r["auc"]))
rows.sort(key=lambda x: -np.nanmean(x[1]))
color = {lab: (C1 if lab.startswith(("IPC", "BOLD")) else
              C3 if lab.startswith("dFC") else CHANCE_C) for lab, _ in rows}
fig, ax = plt.subplots(figsize=(10, 5.6))
dot_rows(ax, [(lab, a, color[lab]) for lab, a in rows])
legend(ax, [("IPC / BOLD", C1), ("dFC", C3),
            ("Distances / Graph / RSS", CHANCE_C)])
ax.set_title("1. Every feature set decodes only slightly above chance;\n"
             "IPC noLowOrder and BOLD are the best", pad=26)
finish(fig, "1_feature_families",
       "Blank vs MS, ridge (tuned), one row per TR, kfold (25 folds). "
       "Dashed line: chance.")

# %%
################################################
# 2) Schemes (gsridge, IPC noLowOrder and BOLD, Blank vs MS)
################################################
SCHEMES = [  # (label, model, scheme)
    ("per TR", "gsridge", "TR"),
    ("trial mean", "gsridge", "trial mean"),
    ("trial variance", "gsridge", "trial var"),
    ("MIL min", "gsridge", "MIL min"),
    ("MIL max", "gsridge", "MIL max"),
    ("MIL instance (MI-SVM)", "milMISVM", "MIL instance"),
    ("PCA 90 %", "gsridge", "TR + pca90"),
    ("CBPM", "gsridge", "TR + cbpm"),
    ("network means", "gsridge", "TR + netmean"),
]
fig, ax = plt.subplots(figsize=(10, 5.6))
n = len(SCHEMES)
for j, (feat, c, dy) in enumerate([("IPCnoLowOrder", C1, 0.17),
                                    ("BOLD", C2, -0.17)]):
    for i, (label, model, sch) in enumerate(SCHEMES):
        r = pick(kfold, target="BlankvsMS", model=model, features=feat,
                 scheme=sch, confounds="none")
        if r is None:
            continue
        y = n - 1 - i + dy
        m, sd = np.nanmean(r["auc"]), np.nanstd(r["auc"], ddof=1)
        ax.plot([m - sd, m + sd], [y, y], color=c, lw=2.5,
                solid_capstyle="round")
        ax.plot(m, y, "o", ms=8, color=c, mec="white", mew=1.2, zorder=3)
        ax.text(m + sd + 0.012, y, f"{m:.3f}", va="center", fontsize=9,
                color=INK)
ax.set_yticks(range(n), [s[0] for s in SCHEMES][::-1], fontsize=10)
ax.set_ylim(-0.7, n - 0.3)
ax.set_xlim(*XLIM)
ax.axvline(0.5, color=INK_2, ls=(0, (4, 3)), lw=1.2, zorder=0)
ax.xaxis.grid(True, color=GRID)
ax.set_axisbelow(True)
ax.set_xlabel("ROC AUC (mean ± SD over folds)")
legend(ax, [("IPC noLowOrder", C1), ("BOLD atlas", C2)])
ax.set_title("2. Aggregating the TRs of a trial or MIL doesn't help:\n"
             "plain per-TR models are as good as any scheme", pad=26)
finish(fig, "2_schemes",
       "Blank vs MS, ridge (tuned) except MI-SVM, kfold (25 folds). "
       "Missing dot = not run.")

# %%
################################################
# 3) Subject identity (logithc, with / without subject confound)
################################################
subject_only = pick(load("kfold", since=None), target="BlankvsMS",
                    model="logithc", features="SUBJECT", scheme="TR",
                    confounds="none")
PAIRS = [("IPC noLowOrder", "IPCnoLowOrdernoGSR"), ("BOLD spheres", "BOLDspheres"),
         ("dFC 20 s sliding", "dFC20noLowOrder"),
         ("dFC 15 s static", "dFC15staticnoLowOrder"), ("RSS", "RSS")]
rows = []
for label, feat in PAIRS:
    for conf, c, suffix in [("none", C1, ""), ("subject", C2, " (subject removed)")]:
        r = pick(kfold, target="BlankvsMS", model="logithc", features=feat,
                 scheme="TR", confounds=conf)
        if r is not None:
            rows.append((label + suffix, r["auc"], c))
fig, ax = plt.subplots(figsize=(10, 5.6))
dot_rows(ax, rows)
if subject_only is not None:
    s_auc = np.nanmean(subject_only["auc"])
    ax.axvline(s_auc, color=C4, lw=1.5, ls=":", zorder=0)
    ax.text(s_auc + 0.01, len(rows) - 0.6,
            f"subject ID only: {s_auc:.3f}", color=C4, fontsize=10)
legend(ax, [("no confound", C1), ("subject confound removed", C2)])
ax.set_title("3. In kfold, part of the signal is who the subject is:\n"
             "knowing only the subject ID scores higher than any brain feature",
             pad=26)
finish(fig, "3_subject_identity",
       "Blank vs MS, logistic regression, one row per TR, kfold (25 folds). "
       "Subjects report Blank in 3-68 % of trials. Subject-ID-only run: "
       "October (older pipeline version).")

# %%
################################################
# 3b) LOSO vs kfold with subject confound
################################################
# Two ways to remove what is subject-specific: kfold with --confounds subject
# (each subject's mean is regressed out, the subject is in training and test)
# and LOSO (the test subject is never seen). Same model (logithc, per TR)
# and features. Note: the SD is over 25 folds in kfold but over 46 subjects
# in LOSO, so the LOSO lines are longer by construction.
COMPARE = [("IPC noLowOrder", "IPCnoLowOrdernoGSR"),
           ("IPC + Distances", "IPCnoLowOrdernoGSR_DISTANCES_distance"),
           ("BOLD atlas", "BOLD")]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
n = len(COMPARE)
for ax, target in zip(axes, ["BlankvsMS", "BlankvsThought"]):
    for i, (label, feat) in enumerate(COMPARE):
        for run, c, dy in [
            (pick(kfold, target=target, model="logithc", features=feat,
                  scheme="TR", confounds="subject"), C2, 0.15),
            (pick(loso, target=target, model="logithc", features=feat,
                  scheme="TR"), C3, -0.15),
        ]:
            if run is None:
                continue
            y = n - 1 - i + dy
            m, sd = np.nanmean(run["auc"]), np.nanstd(run["auc"], ddof=1)
            ax.plot([m - sd, m + sd], [y, y], color=c, lw=2.5,
                    solid_capstyle="round")
            ax.plot(m, y, "o", ms=8, color=c, mec="white", mew=1.2, zorder=3)
            ax.text(m + sd + 0.012, y, f"{m:.3f}", va="center", fontsize=9,
                    color=INK)
    ax.set_yticks(range(n), [c[0] for c in COMPARE][::-1], fontsize=10)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlim(*XLIM)
    ax.axvline(0.5, color=INK_2, ls=(0, (4, 3)), lw=1.2, zorder=0)
    ax.xaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.set_xlabel("ROC AUC (mean ± SD)")
    ax.set_title(target.replace("vs", " vs "), fontsize=12)
fig.legend(handles=[plt.Line2D([], [], marker="o", lw=2.5, ms=8, color=c,
                               label=l)
                    for l, c in [("kfold, subject confound removed", C2),
                                 ("LOSO (new subjects)", C3)]],
           loc="upper left", bbox_to_anchor=(0.01, 0.95), ncol=2,
           fontsize=10, frameon=False)
fig.suptitle("3b. Removing the subject effect in kfold and testing on new "
             "people (LOSO) give similar AUCs", x=0.01, ha="left",
             fontsize=13, y=1.04)
finish(fig, "3b_loso_vs_kfold_confound",
       "Logistic regression, one row per TR. kfold: 25 folds, subject "
       "regressed out (--confounds subject); LOSO: 46 held-out subjects. "
       "SD over folds (kfold) or subjects (LOSO): LOSO lines are longer by "
       "construction. Missing rows: run not available yet.")

# %%
################################################
# 4) LOSO: generalization to new people
################################################
LOSO_RUNS = {  # target: [(label, features, model, scheme)]
    "BlankvsMS": [("IPC + Distances", "IPCnoLowOrdernoGSR_DISTANCES_distance",
                   "logithc", "TR"),
                  ("IPC noLowOrder", "IPCnoLowOrdernoGSR", "logithc", "TR"),
                  ("BOLD atlas", "BOLD", "logithc", "TR"),
                  ("Distances + GS", "DISTANCES_distance_GSbrain", "logithc",
                   "TR")],
    "BlankvsThought": [("IPC + Distances", "IPCnoLowOrdernoGSR_DISTANCES_distance",
                        "logithc", "TR"),
                       ("IPC noLowOrder", "IPCnoLowOrdernoGSR", "logithc", "TR"),
                       ("BOLD atlas", "BOLD", "logithc", "TR"),
                       ("Distances + GS", "DISTANCES_distance_GSbrain",
                        "logithc", "TR")],
}
fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), sharey=True,
                         gridspec_kw={"width_ratios": [4, 4]})
rng = np.random.default_rng(0)
for ax, (target, runs) in zip(axes, LOSO_RUNS.items()):
    dummy = pick(loso, target=target, model="dummy_stratified")
    d_auc = subject_auc(dummy) if dummy is not None else None
    cols = runs + [("chance", None, "dummy_stratified", "TR")]
    for x, (label, feat, model, sch) in enumerate(cols):
        r = (dummy if model.startswith("dummy") else
             pick(loso, target=target, features=feat, model=model, scheme=sch))
        if r is None:
            continue
        a = subject_auc(r)
        c = CHANCE_C if model.startswith("dummy") else [C1, C3, C2, C4][x % 4]
        ax.boxplot(a.dropna(), positions=[x], widths=0.45, showfliers=False,
                   patch_artist=True,
                   boxprops=dict(facecolor=c, alpha=0.15, edgecolor=c),
                   medianprops=dict(color=c, lw=2), whiskerprops=dict(color=c),
                   capprops=dict(color=c))
        ax.scatter(x + rng.uniform(-0.12, 0.12, len(a)), a, s=16, color=c,
                   edgecolor="white", lw=0.5, zorder=3)
        txt = f"{np.nanmean(a):.3f}\n{int((a > 0.5).sum())}/{int(a.notna().sum())} > 0.5"
        if d_auc is not None and not model.startswith("dummy"):
            both = pd.concat([a, d_auc], axis=1, join="inner").dropna()
            p = wilcoxon(both.iloc[:, 0], both.iloc[:, 1],
                         alternative="greater").pvalue
            txt += f"\np = {p:.0e}"
        ax.text(x, 1.02, txt, ha="center", va="bottom", fontsize=9,
                color=INK, transform=ax.get_xaxis_transform())
    ax.axhline(0.5, color=INK_2, ls=(0, (4, 3)), lw=1.2, zorder=0)
    ax.set_xticks(range(len(cols)), [c[0] for c in cols], fontsize=10)
    ax.set_xlabel(target.replace("vs", " vs "), fontsize=11)
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.set_ylim(0.15, 0.95)
axes[0].set_ylabel("ROC AUC of each held-out subject")
fig.suptitle("4. The signal generalizes to new people: weak (AUC ≈ 0.54-0.59) "
             "but above chance in 32-37 of 46 subjects",
             x=0.01, ha="left", fontsize=13, y=1.0)
finish(fig, "4_loso",
       "Leave-one-subject-out, logistic regression, one row per TR. Each dot is "
       "one held-out subject. p: paired Wilcoxon vs chance (dummy), one-sided.")

# %%
################################################
# 4b) All LOSO runs on IPC noLowOrder
################################################
# Every LOSO run on IPCnoLowOrder or IPCnoLowOrdernoGSR (optionally +
# Distances; PCA, per TR or per trial), one figure per contrast. Other IPC
# variants (e.g. noLowOrdernoAttLimb) are left out. Only the newest chance
# (dummy) run is shown. SD over
# the held-out subjects. Runs from before SINCE are marked with the month
# (older pipeline version). New runs show up automatically.
MODEL_NAMES = {
    "logithc": "logistic regression", "gsridge": "ridge (tuned)",
    "gssvm": "linear SVM (tuned)", "gssvm_rbf": "rbf SVM (tuned, grid 1)",
    "gssvm_rbf2": "rbf SVM (tuned, grid 2)", "svm": "rbf SVM (default)",
    "gsxgbes": "gradient boosting (tuned)", "gsxgb": "gradient boosting (tuned)",
    "dummy_stratified": "chance",
}
NONLINEAR = {"svm", "gssvm_rbf", "gssvm_rbf2", "gsxgbes", "gsxgb", "gsrf",
             "optunasvm_rbf"}
all_loso = load("loso", since=None)
for target in ["BlankvsMS", "BlankvsThought"]:
    t_runs = all_loso[all_loso["target"] == target]
    is_ipc = t_runs["features"].str.fullmatch(
        r"IPCnoLowOrder(noGSR)?(_DISTANCES_distance)?")
    dummies = t_runs[t_runs["model"].str.startswith("dummy")]
    newest_dummy = (dummies.loc[[dummies["path"].map(
        lambda f: f.stat().st_mtime).idxmax()]] if len(dummies) else dummies)
    runs = pd.concat([t_runs[is_ipc & ~t_runs["model"].str.startswith("dummy")],
                      newest_dummy])
    rows = []
    for _, r in runs.iterrows():
        if r["model"].startswith("dummy"):
            label, c = "chance", CHANCE_C
        else:
            parts = [MODEL_NAMES.get(r["model"], r["model"]),
                     "per trial" if r["scheme"].startswith("trial") else "per TR"]
            if "DISTANCES" in r["features"]:
                parts.append("+ Distances")
            if r["features"].split("_")[0] == "IPCnoLowOrder":
                parts.append("GSR")
            if "+" in r["scheme"]:
                parts.append(r["scheme"].split(" + ")[1].upper())
            when = pd.Timestamp(r["path"].stat().st_mtime, unit="s")
            if when < pd.Timestamp(SINCE):
                parts.append(f"({when:%b})")
            label = ", ".join(parts[:2]) + (" " + " ".join(parts[2:])
                                             if len(parts) > 2 else "")
            c = C2 if r["model"] in NONLINEAR else C1
        rows.append((label, r["auc"], c))
    rows.sort(key=lambda x: (x[0] == "chance", -np.nanmean(x[1])))
    fig, ax = plt.subplots(figsize=(10, 0.42 * len(rows) + 1.8))
    dot_rows(ax, rows)
    legend(ax, [("linear", C1), ("nonlinear", C2), ("chance", CHANCE_C)])
    ax.set_title(f"4b. All LOSO models on IPC noLowOrder: "
                 f"{target.replace('vs', ' vs ')}", pad=26)
    finish(fig, f"4b_loso_ipc_models_{target}",
           "Leave-one-subject-out (46 held-out subjects; SD over subjects). "
           "Per trial = one row per trial (mean of its TRs): lower AUC than "
           "per TR for the same model. GSR: global signal regressed out. "
           "Month = older pipeline version.")

# %%
################################################
# 5) Model: linear vs nonlinear (LOSO, one row per trial)
################################################
MODELS = [  # (label, model)
    ("logistic regression (linear)", "logithc"),
    ("linear SVM (tuned C)", "gssvm"),
    ("rbf SVM (tuned, grid 1)", "gssvm_rbf"),
    ("rbf SVM (tuned, grid 2)", "gssvm_rbf2"),
    ("rbf SVM (default C, gamma)", "svm"),
    ("gradient boosting (gsxgbes)", "gsxgbes"),
]
rows = []
for label, model in MODELS:
    r = pick(loso, target="BlankvsMS", model=model,
             features="IPCnoLowOrdernoGSR", scheme="trial mean")
    if r is not None:
        rows.append((label, r["auc"], C1 if label.startswith(("logistic", "linear"))
                     else C2))
missing = [l for l, m in MODELS if l not in [r[0] for r in rows]]
# Per trial gives lower AUCs than per TR (fewer, averaged samples): the per-TR
# logistic regression of slide 4 is a gray reference, not part of the
# comparison (per TR the SVMs and gradient boosting would take days)
ref = pick(loso, target="BlankvsMS", model="logithc",
           features="IPCnoLowOrdernoGSR", scheme="TR")
if ref is not None:
    rows.append(("reference: logistic regression, per TR",
                 ref["auc"], CHANCE_C))
fig, ax = plt.subplots(figsize=(10, 4.6))
dot_rows(ax, rows)
legend(ax, [("linear, per trial", C1), ("nonlinear, per trial", C2),
            ("per TR (reference)", CHANCE_C)])
ax.set_title("5. Nonlinear models don't beat a linear one (per trial)\n"
             "(tuned rbf SVMs end up with a near-linear kernel)", pad=26)
finish(fig, "5_models",
       "Blank vs MS, IPC noLowOrder without GSR, leave-one-subject-out "
       "(46 subjects). Models compared on one row per trial (mean of its TRs); per trial "
       "gives lower AUCs than per TR (gray)."
       + (f" Still running: {', '.join(missing)}." if missing else ""))

# %%
################################################
# 5b) Models on IPC noLowOrder (kfold, one row per TR)
################################################
# Every model run on IPC noLowOrder per TR (Blank vs MS, kfold, 25 folds, no
# confound), including older runs (marked "Oct": older pipeline version).
# GSR made no difference in the paired comparisons, so both versions are
# shown.
IPC_MODELS = [  # (label, model, features)
    ("logistic regression", "logithc", "IPCnoLowOrdernoGSR"),
    ("ridge (tuned)", "gsridge", "IPCnoLowOrdernoGSR"),
    ("logistic regression, GSR", "logithc", "IPCnoLowOrder"),
    ("ridge (tuned), GSR", "gsridge", "IPCnoLowOrder"),
    ("elastic net (tuned), GSR", "gssgdenet", "IPCnoLowOrder"),
    ("MI-SVM (MIL, linear), GSR", "milMISVM", "IPCnoLowOrder"),
    ("gradient boosting (tuned), GSR", "gsxgbes", "IPCnoLowOrder"),
    ("chance", "dummy_stratified", "IPCnoLowOrdernoGSR"),
]
all_kfold = load("kfold", since=None)
rows = []
for label, model, feat in IPC_MODELS:
    r = pick(all_kfold, target="BlankvsMS", model=model, features=feat,
             confounds="none",
             scheme="MIL instance" if model.startswith("mil") else "TR")
    if r is None or np.sum(~np.isnan(r["auc"])) < 25:
        continue
    when = pd.Timestamp(r["path"].stat().st_mtime, unit="s")
    if when < pd.Timestamp(SINCE):
        label += f" ({when:%b})"
    c = (CHANCE_C if model.startswith("dummy") else
         C2 if model in ("gsxgbes", "gsxgb", "svm", "gssvm_rbf") else C1)
    rows.append((label, r["auc"], c))
fig, ax = plt.subplots(figsize=(10, 5.0))
dot_rows(ax, rows)
legend(ax, [("linear", C1), ("nonlinear", C2), ("chance", CHANCE_C)])
ax.set_title("5b. On IPC noLowOrder, every model scores the same (AUC ≈ 0.59);\n"
             "gradient boosting does not beat logistic regression", pad=26)
finish(fig, "5b_models_ipc_kfold",
       "Blank vs MS, IPC noLowOrder, one row per TR, kfold (25 folds), no "
       "confound. Runs marked with a month are from an older pipeline "
       "version. GSR: global signal regressed out (no difference in paired "
       "comparisons).")

# %%
################################################
# 6) Conclusions and next steps
################################################
CONCLUSIONS = [
    "Blank can be decoded from fMRI, but only weakly: best AUC ≈ 0.58-0.59 "
    "in new people (LOSO), above chance in ~80 % of subjects (p < 1e-4).",
    "Instantaneous phase connectivity of higher-order networks (IPC noLowOrder) "
    "is the best feature set; adding the distances helps slightly but "
    "consistently. BOLD is close; graph metrics, distances alone and RSS are "
    "near chance.",
    "Neither the trial scheme (aggregation, MIL), feature reduction (PCA, CBPM, "
    "network means), global signal regression nor the model (linear vs "
    "nonlinear) changes the result: the limit is the signal, not the method.",
    "kfold results are inflated by subject identity (subjects report Blank in "
    "3-68 % of trials); LOSO or subject-confound removal are the fair tests.",
]
NEXT = [
    "Within-subject normalization of the features (built per subject), "
    "evaluated with LOSO",
    "Within-subject permutation test, and nuisance baselines (motion, WM/CSF, "
    "global signal)",
    "Person-level check: does the predicted Blank rate of a new person track "
    "their reported Blank rate?",
    "Label quality: Blank vs Thought, confidence / arousal",
]
fig = plt.figure(figsize=(11, 5.6))
fig.text(0.03, 0.93, "6. Conclusions so far", fontsize=16, color=INK,
         weight="bold", va="top")
LINE = 0.052  # height of one text line (figure fraction)
y = 0.84
for c in CONCLUSIONS:
    lines = textwrap.wrap(c, 105)
    fig.text(0.04, y, "•", fontsize=13, color=C1, va="top")
    fig.text(0.065, y, "\n".join(lines), fontsize=12, color=INK, va="top",
             linespacing=1.35)
    y -= LINE * len(lines) + 0.035
fig.text(0.03, y - 0.01, "Next steps", fontsize=14, color=INK, weight="bold",
         va="top")
y -= 0.08
for c in NEXT:
    fig.text(0.04, y, "→", fontsize=12, color=C2, va="top")
    fig.text(0.065, y, c, fontsize=11.5, color=INK, va="top")
    y -= 0.065
if SAVE:
    OUT_PATH.mkdir(parents=True, exist_ok=True)
    for ext in ["png", "pdf"]:
        fig.savefig(OUT_PATH / f"6_conclusions.{ext}", bbox_inches="tight")
plt.show()

# %%
