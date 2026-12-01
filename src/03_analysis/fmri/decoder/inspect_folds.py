#%%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy.stats import false_discovery_control, spearmanr
from scipy.stats import t as stats_t
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    balanced_accuracy_score,
    accuracy_score,
    recall_score,
    precision_score,
)

TR = 1.5
target = 'BlankvsMS'
cv = 'loso'  # 'kfold' or 'loso' (LOSO: one fold = one held-out subject)
# dimred = args.dimred (eventually)
window_start = -10
window_end = 0
model = 'logithc'
features = 'IPCnoLowOrdernoGSR'
confounds = None  # 'subject' for the --confounds subject models
aggregate = None # 'mean' / 'var' for the --aggregate models
# --mil of 01_train.py, None (or NaN) for no MIL:
# 'min' / 'max': embedded MIL (one row per trial), any model -> "_mil-max"
# 'MISVM' / 'miSVM' / 'MISVMrbf' / 'miSVMrbf': instance MIL, replaces the
#   model -> "model-milMISVM" (the model above is ignored)
mil = None
tune_threshold = False  # True for the --tune-threshold models ("_thr-tuned")
# How the TR scores of a trial become one trial score (sections 3-7):
# "max" (the most Blank-like TR) or "mean" (average over the trial's TRs)
trial_score = "max"
#'IPCnoLowOrder'
#'GRAPHipc_EFFICIENCYWEIP02_GRAPHipc_COMMUNITYLOUVAIN_GRAPHipc_DENSITYUNDSIGN_GSbrain_DISTANCES_distance'#'DISTANCES_distance' #'IPCnoLowOrder'

# Same file name as 01_train.py
has_mil = mil is not None and not pd.isna(mil)
if has_mil and mil not in ["min", "max"]:
    model = f"mil{mil}"
data_path = Path(f"/data/project/mb_decoder/output/03_analysis/decoder/cv_{cv}")
aggregate_suffix = f"_agg-{aggregate}" if aggregate else ""
confounds_suffix = f"_confounds-{confounds}" if confounds else ""
mil_suffix = f"_mil-{mil}" if has_mil and mil in ["min", "max"] else ""
threshold_suffix = "_thr-tuned" if tune_threshold else ""
model_name = (
    f"model-{model}_target-{target}_window-{window_start}-{window_end}_"
    f"features-{features}{aggregate_suffix}{confounds_suffix}{mil_suffix}"
    f"{threshold_suffix}_fold_predictions.csv"
)
print(model_name)

raw_df = pd.read_csv(data_path / model_name, sep=";", index_col=0)
# LOSO files have no trial_group column: same trial ID as in the kfold files
if "trial_group" not in raw_df.columns:
    raw_df["trial_group"] = (
        raw_df["subject"].astype(str) + "_trial-" + raw_df["n_trial"].astype(str)
    )

# Classes: julearn binarizes y with pos_labels = the first class of the
# target name, so for BlankvsMS: target 1 = Blank, target 0 = MS.
pos_class, neg_class = target.split("vs")
class_names = {1: pos_class, 0: neg_class}

# One column per CV repeat R (every sample is in a test fold once per repeat,
# so each column holds that sample's out-of-sample output in repeat R).
# julearn names the columns "p<column index>" of what the method returns.
# It is the column number, NOT the class:
# predict_repeatR_p0 = predicted label (1 = pos_class, e.g. Blank). predict
#       returns one column, so there is only p0
# proba_repeatR_p0 = P(class 0) (e.g. P(MS))
# proba_repeatR_p1 = P(class 1) (e.g. P(Blank)) = 1 - proba_repeatR_p0
# decision_repeatR_p0 = signed decision score. With 2 classes
#       decision_function returns one column, the score of class 1:
#       > 0 means the model predicts class 1 (e.g. Blank)
#       < 0 means it predicts class 0 (e.g. MS)
# fold_repeatR = test fold of the sample in repeat R
# So both proba_repeatR_p1 and decision_repeatR_p0 are the Blank score
# (higher = more Blank).

# Continuous score of the positive class used for plots and AUC. Models
# without predict_proba (e.g. ridge) only have the decision score.
if "proba_repeat0_p1" in raw_df.columns:
    score_template = "proba_repeat{}_p1"
    score_threshold = 0.5
else:
    score_template = "decision_repeat{}_p0"
    score_threshold = 0.0
score_label = f"{pos_class} score ({score_template.format('R')})"
print(f"Using '{score_template.format('R')}' as {pos_class} (class 1) score")

# Trial-level models (--aggregate, --mil min/max) have one row per trial and
# no seconds_to_probe: no temporal plots for them.
is_trial_level = "seconds_to_probe" not in raw_df.columns
print("Trial-level model (1 row per trial)" if is_trial_level
      else "TR-level model (1 row per TR)")

trial_col = "trial_group"
repeats = sorted(
    int(c.removeprefix("predict_repeat").removesuffix("_p0"))
    for c in raw_df.columns
    if c.startswith("predict_repeat")
)
print(f"{len(repeats)} repeat(s)")

# Long format: one row per sample (TR or trial) and repeat, with that
# repeat's fold, score (decision score or P(pos_label), not averaged) and
# predicted label. Older files only have "fold" (single repeat).
meta_cols = [
    c
    for c in [
        "subject", "timepoint", "n_trial", "seconds_to_probe", trial_col,
        "target",
    ]
    if c in raw_df.columns
]
long_df = pd.concat(
    [
        raw_df[meta_cols].assign(
            sample=raw_df.index,
            repeat=r,
            fold=raw_df.get(f"fold_repeat{r}", raw_df["fold"]),
            score=raw_df[score_template.format(r)],
            predict=raw_df[f"predict_repeat{r}_p0"],
        )
        for r in repeats
    ],
    ignore_index=True,
)
# Each trial is plotted once per repeat: one line per trial and repeat
unit_col = "trial_repeat"
long_df[unit_col] = (
    long_df[trial_col] + "_repeat" + long_df["repeat"].astype(str)
)


# %%

y_col = "score"  # or "predict" for the predicted labels


# 1-s bins over the window: [-10, -9), [-9, -8), ..., [-1, 0)
bin_edges = np.arange(window_start, window_end + 1, TR)


def binned_stats(data, y_col=y_col):
    """Mean and std of y_col per 1-s bin of seconds_to_probe.

    Timepoints are first averaged within each trial-repeat line and bin, so
    every line weighs the same in a bin no matter how many TRs it has there.
    With a 1.5 s TR a trial has at most one timepoint per bin, so the number
    of lines ("n") varies across bins.
    """
    t_df = data.assign(
        sec_bin=pd.cut(data["seconds_to_probe"], bin_edges, right=False)
    )
    per_trial = t_df.groupby(["sec_bin", unit_col], observed=True)[y_col].mean()
    stats = per_trial.groupby(level="sec_bin", observed=True).agg(
        ["mean", "std", "count"]
    )
    stats = stats.rename(columns={"count": "n"})
    stats["center"] = [b.mid for b in stats.index]
    return stats


def plot_binned(data, ax=None, y_col=y_col, color="darkblue", label=None, **kwargs):
    """Draw binned mean +/- std (kwargs absorbs FacetGrid's extra args)."""
    ax = ax or plt.gca()
    stats = binned_stats(data, y_col=y_col)
    ax.plot(
        stats["center"], stats["mean"], color=color, lw=2, marker="o", ms=4,
        label=label,
    )
    ax.fill_between(
        stats["center"],
        stats["mean"] - stats["std"],
        stats["mean"] + stats["std"],
        color=color,
        alpha=0.15,
        lw=0,
    )


def plot_trials(df, target, y_col=y_col):
    """Prediction over the temporal window for trials with given target."""
    t_df = df[df["target"] == target].sort_values(
        [unit_col, "seconds_to_probe"]
    )

    # One line per trial and repeat, all subjects together
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.lineplot(
        data=t_df,
        x="seconds_to_probe",
        y=y_col,
        units=unit_col,
        estimator=None,
        color="lightblue",
        alpha=0.5,
        lw=1,
        ax=ax,
    )
    plot_binned(t_df, ax=ax, y_col=y_col, label=f"mean ± SD ({TR}s bins)")
    ax.axhline(score_threshold, color="gray", ls="--", lw=1)
    ax.set_xlim(window_start, window_end)
    ax.set_xticks(range(window_start, window_end + 1))
    ax.set_ylabel(score_label if y_col == "score" else y_col)
    ax.legend()
    ax.set_title(
        f"True class {class_names[target]} (target == {target}): "
        f"{t_df[trial_col].nunique()} trials x "
        f"{t_df['repeat'].nunique()} repeats, "
        f"{t_df['subject'].nunique()} subjects"
    )
    plt.show()

    # One panel per subject, one line per trial and repeat
    g = sns.relplot(
        data=t_df,
        x="seconds_to_probe",
        y=y_col,
        col="subject",
        col_wrap=8,
        units=unit_col,
        estimator=None,
        kind="line",
        alpha=0.6,
        lw=1,
        height=1.8,
        aspect=1.2,
    )
    g.map_dataframe(plot_binned, y_col=y_col, color="darkblue")
    g.set(
        xlim=(window_start, window_end),
        xticks=range(window_start, window_end + 1, 2),
    )
    g.set_titles("{col_name}", size=12)
    g.figure.suptitle(
        f"True class {class_names[target]} (target == {target})", y=1.01
    )
    plt.show()


# %%
# 1) Blank score over the window for the true Blank trials (target == 1)
if not is_trial_level:
    plot_trials(long_df, target=1)

# %%
# 2) Blank score over the window for the true MS trials (target == 0)
if not is_trial_level:
    plot_trials(long_df, target=0)

# %% 3) Trial summary of predictions, per repeat (folds differ by repeat).
# Trial score = trial_score ("max" or "mean") of its TR scores.
# Trial-level models already have one row per trial (max of 1 value).
summary = long_df.groupby(["repeat", trial_col]).agg(
    subject=("subject", "first"),
    fold=("fold", "first"),
    target=("target", "first"),
    score=("score", trial_score),
    # any "1" predicted within the trial -> 1
    predict=("predict", "max"),
).reset_index()

# %% 4) Trial-level metrics: one value per repeat, then mean and std
def safe_auc(y_true, score):
    """AUC, NaN if only one class is present (e.g. a LOSO subject)."""
    return roc_auc_score(y_true, score) if y_true.nunique() == 2 else np.nan


def trial_metrics(t_summary):
    y_true = t_summary["target"]
    y_pred = t_summary["predict"]
    return pd.Series(
        {
            "auc": safe_auc(y_true, t_summary["score"]),
            "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
            "accuracy": accuracy_score(y_true, y_pred),
            "recall": recall_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred),
        }
    )


metrics = summary.groupby("repeat").apply(trial_metrics)
metrics.agg(["mean", "std"]).T

# %%
# 5) AUC and balanced accuracy: timepoints (not summarized) vs trials
# (summary). One score per repeat and fold, as in the scores file.
def split_scores(data, level):
    rows = []
    for (i_repeat, split), t_df in data.groupby(["repeat", "fold"]):
        rows.append(
            {
                "repeat": i_repeat,
                "fold": split,
                "level": level,
                "auc": safe_auc(t_df["target"], t_df["score"]),
                "balanced_accuracy": balanced_accuracy_score(
                    t_df["target"], t_df["predict"]
                ),
                "recall": recall_score(t_df["target"], t_df["predict"]),
                "precision": precision_score(t_df["target"], t_df["predict"]),
            }
        )
    return pd.DataFrame(rows)


# Trial-level models: the timepoint level would be the same as the trial one
scores = pd.concat(
    ([] if is_trial_level else [split_scores(long_df, "timepoint")])
    + [split_scores(summary, "trial")]
).melt(
    id_vars=["repeat", "fold", "level"], var_name="metric", value_name="score"
)

model_title = (
    f"Model = {model}, Features = {features}"
    f"{f', Agg = {aggregate}' if aggregate else ''}"
    f"{f', MIL = {mil}' if has_mil else ''}"
    f"{f', Confounds = {confounds}' if confounds else ''}"
    f"{', thr-tuned' if tune_threshold else ''}"
    f", CV = {cv}, trial score = {trial_score}"
)

#%%
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 4))

for ax, metric_names, chance in [
    (ax1, ["auc", "balanced_accuracy"], 0.5),
    (ax2, ["recall", "precision"],      0.2),
]:
    subset = scores[scores["metric"].isin(metric_names)]
    sns.boxplot(data=subset, x="metric", y="score", hue="level", ax=ax)
    sns.stripplot(
        data=subset, x="metric", y="score", hue="level", dodge=True,
        palette="dark:k", size=4, legend=False, ax=ax,
    )
    ax.axhline(chance, color="gray", ls="--", lw=1)
ax1.set_ylabel("score")
ax2.set_ylabel("")
plt.suptitle(f"{model_title}")
scores.groupby(["metric", "level"])["score"].describe()

# %%
# 6) Per subject: metrics on that subject's trials, one value per repeat,
# then mean and std over repeats. AUC and AP (average precision) need both
# classes in the subject (NaN otherwise). Chance level of AP is the fraction
# of positive trials (n_pos / n_trials), not 0.5. With few Blank trials per subject these are noisy: look at
# n_pos next to them.
def subject_metrics(t_summary):
    y_true = t_summary["target"]
    both = y_true.nunique() == 2
    return pd.Series(
        {
            "auc": roc_auc_score(y_true, t_summary["score"]) if both else np.nan,
            "ap": (
                average_precision_score(y_true, t_summary["score"])
                if both else np.nan
            ),
            "balanced_accuracy": (
                balanced_accuracy_score(y_true, t_summary["predict"])
                if both else np.nan
            ),
            "recall": (
                recall_score(y_true, t_summary["predict"])
                if (y_true == 1).any() else np.nan
            ),
            "n_trials": len(y_true),
            "n_pos": int((y_true == 1).sum()),
        }
    )


subj_metrics = (
    summary.groupby(["subject", "repeat"]).apply(subject_metrics)
    .groupby("subject")
    .agg(
        auc=("auc", "mean"),
        auc_std=("auc", "std"),
        ap=("ap", "mean"),
        ap_std=("ap", "std"),
        balanced_accuracy=("balanced_accuracy", "mean"),
        recall=("recall", "mean"),
        n_trials=("n_trials", "first"),
        n_pos=("n_pos", "first"),
    )
    .astype({"n_trials": int, "n_pos": int})
    .sort_values("auc", ascending=False)
)
subject_order = subj_metrics.index.tolist()
subj_metrics

# %%
# 7) Per subject: the Blank score of every trial (mean over repeats, each
# trial has one score per repeat), colored by its true class. Subjects are
# sorted by AUC (left = best decoded). A well decoded subject has its Blank
# trials above its MS trials.
trial_scores = summary.groupby(trial_col).agg(
    subject=("subject", "first"),
    target=("target", "first"),
    score=("score", "mean"),
)
trial_scores["true class"] = trial_scores["target"].map(class_names)

fig, (ax1, ax2) = plt.subplots(
    2, 1, figsize=(max(10, 0.35 * len(subject_order)), 7), sharex=True,
    gridspec_kw={"height_ratios": [2, 1]},
)
sns.stripplot(
    data=trial_scores, x="subject", y="score", hue="true class",
    hue_order=[pos_class, neg_class], order=subject_order, dodge=True,
    size=3, alpha=0.7, ax=ax1,
)
ax1.axhline(score_threshold, color="gray", ls="--", lw=1)
ax1.set_ylabel(score_label)
ax1.set_xlabel("")

ax2.bar(
    range(len(subject_order)), subj_metrics["auc"],
    yerr=subj_metrics["auc_std"], color="darkblue", alpha=0.7,
)
ax2.axhline(0.5, color="gray", ls="--", lw=1)
ax2.set_ylabel("AUC (mean ± SD\nover repeats)")
ax2.set_xticks(
    range(len(subject_order)),
    [
        f"{s} ({subj_metrics.loc[s, 'n_pos']}/{subj_metrics.loc[s, 'n_trials']})"
        for s in subject_order
    ],
    rotation=90,
)
ax2.set_xlabel(f"subject (n {pos_class} / n trials)")
fig.suptitle(f"Per subject, one point per trial // {model_title}")
plt.tight_layout()
plt.show()

# %%
# 8) Per subject: AP vs number of positive (e.g. Blank) trials. Subjects
# without both classes (AP NaN) are left out. Line = linear fit with its
# 95 % CI; rho = Spearman correlation. Note: the chance level of AP grows
# with n_pos / n_trials, so part of this correlation is expected by
# construction.
ap_npos = subj_metrics[["ap", "n_pos"]].dropna()
rho, p = spearmanr(ap_npos["ap"], ap_npos["n_pos"])

fig, ax = plt.subplots(figsize=(5, 4))
sns.regplot(
    data=ap_npos, x="ap", y="n_pos", ax=ax,
    scatter_kws=dict(s=25, alpha=0.7), line_kws=dict(color="darkblue"),
)
ax.set_xlabel("AP per subject")
ax.set_ylabel(f"N {pos_class} per")
ax.set_title(
    f"Spearman rho = {rho:.2f}, p = {p:.3f} (n = {len(ap_npos)} subjects)",
    fontsize=10,
)
fig.suptitle(model_title, fontsize=9)
plt.tight_layout()
plt.show()

# %%
# 9) Per subject: AP vs participant variables (participants.tsv). One panel
# per variable, AP on x: line = linear fit with its 95 % CI, rho = Spearman
# correlation. p_fdr: Benjamini-Hochberg over all variables of all groups.
PARTICIPANTS = Path(
    "/data/project/mb_decoder/data/bids/mb_decoder/participants.tsv"
)
PARTICIPANT_VARS = {
    "Confidence in the Blank reports": ["confidence_blank"],
    "Time of day, sleep, stress": [
        "hour_acquisition",
        "hours_sleep_night_before",
        "stress_week_before",
        "stress_just_before_acquisition",
    ],
    "Metacognition (MCQ-30)": [
        "MCQ30_score",
        "MCQ30_subscale_lack_of_cognitive_confidence",
        "MCQ30_subscale_positive_beliefs_about_worry",
        "MCQ30_subscale_cognitive_selfconsciousness",
        "MCQ30_subscale_negative_beliefs_about_uncontrollability_and_danger",
        "MCQ30_subscale_need_to_control_thoughts",
    ],
}
all_vars = [v for t_vars in PARTICIPANT_VARS.values() for v in t_vars]

participants = pd.read_csv(PARTICIPANTS, sep="\t").set_index("participant_id")
# hours_sleep_night_before is text with decimal commas (e.g. "6,5")
participants["hours_sleep_night_before"] = pd.to_numeric(
    participants["hours_sleep_night_before"].astype(str).str.replace(",", "."),
    errors="coerce",
)
# Values > 24 h are typos (e.g. "65"): left out
participants.loc[
    participants["hours_sleep_night_before"] > 24, "hours_sleep_night_before"
] = np.nan

ap_participants = subj_metrics[["ap"]].join(participants[all_vars])

# Spearman correlation of each variable with the AP
corr_rows = []
for var in all_vars:
    t_df = ap_participants[["ap", var]].dropna()
    rho, p = spearmanr(t_df["ap"], t_df[var])
    corr_rows.append({"variable": var, "rho": rho, "p": p, "n": len(t_df)})
corr_participants = pd.DataFrame(corr_rows).set_index("variable")
corr_participants["p_fdr"] = false_discovery_control(corr_participants["p"])

for group, t_vars in PARTICIPANT_VARS.items():
    n_cols = min(3, len(t_vars))
    n_rows = int(np.ceil(len(t_vars) / n_cols))
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(4.2 * n_cols, 3.6 * n_rows), squeeze=False,
        sharex=True,
    )
    for ax, var in zip(axes.flat, t_vars):
        sns.regplot(
            data=ap_participants, x="ap", y=var, ax=ax,
            scatter_kws=dict(s=25, alpha=0.7), line_kws=dict(color="darkblue"),
        )
        c = corr_participants.loc[var]
        ax.set_title(
            f"rho = {c['rho']:.2f}, p = {c['p']:.3f}, p_fdr = {c['p_fdr']:.3f}"
            f" (n = {int(c['n'])})",
            fontsize=9,
        )
        ax.set_xlabel("AP per subject")
        ax.set_ylabel(var.replace("MCQ30_subscale_", "MCQ30: "), fontsize=9)
        ax.xaxis.set_tick_params(labelbottom=True)
    for ax in axes.flat[len(t_vars):]:
        ax.set_visible(False)
    fig.suptitle(f"{group} // {model_title}", fontsize=10)
    plt.tight_layout()
    plt.show()

corr_participants.round(3)

# %%
# 10) Per subject: number of Blank reports vs confidence in the Blank
# reports. Independent of the model: all subjects of the events file (also
# those without Blank reports), all probes (Sleep included). Points are
# jittered horizontally (confidence is 0-4); rho = Spearman correlation.
EVENTS = Path(
    "/data/project/mb_decoder/data/bids/mb_decoder/derivatives/events/"
    "all_events.csv"
)
events = pd.read_csv(EVENTS)
probes = events.groupby(["subject", "n_trial"])["response_prompt"].first()
n_blank = (
    (probes == "Blank").groupby("subject").sum().rename("n_blank")
    .to_frame()
    .assign(n_probes=probes.groupby("subject").size())
    .join(participants["confidence_blank"])
)
blank_conf = n_blank.dropna(subset=["confidence_blank"])
rho, p = spearmanr(blank_conf["confidence_blank"], blank_conf["n_blank"])

fig, ax = plt.subplots(figsize=(5, 4))
sns.regplot(
    data=blank_conf, x="confidence_blank", y="n_blank", ax=ax, x_jitter=0.1,
    scatter_kws=dict(s=25, alpha=0.7), line_kws=dict(color="darkblue"),
)
ax.set_xlabel("Confidence in the Blank reports")
ax.set_ylabel("N Blank reports (of all probes)")
ax.set_title(
    f"Spearman rho = {rho:.2f}, p = {p:.3f} (n = {len(blank_conf)} subjects)",
    fontsize=10,
)
plt.tight_layout()
plt.show()

# %%
# 11) Interplay of AP, N Blank reports, confidence in the Blank reports and
# cognitive self-consciousness (MCQ-30), subjects of the model only.
# a) Spearman correlation of every pair (heatmap: rho, p below)
# b) Every pair as a scatter plot with a linear fit
# c) Partial Spearman of each variable with the AP, controlling for the
#    other two: Pearson correlation of the residuals of the ranks after
#    regressing out the ranks of the other variables (p from a t test with
#    n - 2 - n_controls degrees of freedom).
INTERPLAY_VARS = {
    "ap": "AP",
    "n_blank": "N Blank",
    "confidence_blank": "Confidence Blank",
    "MCQ30_subscale_cognitive_selfconsciousness": "Cognitive self-consc.",
}
interplay = (
    subj_metrics[["ap"]]
    .join(n_blank["n_blank"])
    .join(participants[["confidence_blank",
                        "MCQ30_subscale_cognitive_selfconsciousness"]])
    .dropna()
    .rename(columns=INTERPLAY_VARS)
)
labels = list(INTERPLAY_VARS.values())

# a) Pairwise Spearman
rho_mat, p_mat = spearmanr(interplay[labels])
rho_mat = pd.DataFrame(rho_mat, index=labels, columns=labels)
p_mat = pd.DataFrame(p_mat, index=labels, columns=labels)
annot = rho_mat.round(2).astype(str) + "\np = " + p_mat.round(3).astype(str)

fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(
    rho_mat, annot=annot, fmt="", cmap="RdBu_r", vmin=-1, vmax=1,
    square=True, cbar_kws={"label": "Spearman rho"}, ax=ax,
)
ax.set_title(f"Spearman correlations (n = {len(interplay)} subjects)",
             fontsize=10)
plt.tight_layout()
plt.show()

# b) Every pair
grid = sns.pairplot(
    interplay[labels], kind="reg", diag_kind="hist", height=2.2,
    plot_kws=dict(scatter_kws=dict(s=15, alpha=0.7),
                  line_kws=dict(color="darkblue")),
)
grid.figure.suptitle(model_title, fontsize=9, y=1.02)
plt.show()


# c) Partial Spearman with the AP
def partial_spearman(data, x, y, controls):
    ranks = data[[x, y] + controls].rank()
    design = np.column_stack([np.ones(len(ranks)), ranks[controls]])
    resid = {
        v: ranks[v] - design @ np.linalg.lstsq(design, ranks[v], rcond=None)[0]
        for v in (x, y)
    }
    r = np.corrcoef(resid[x], resid[y])[0, 1]
    dof = len(ranks) - 2 - len(controls)
    t = r * np.sqrt(dof / (1 - r**2))
    return r, 2 * stats_t.sf(abs(t), dof)


partial_rows = []
for var in labels[1:]:
    controls = [v for v in labels[1:] if v != var]
    r_simple, p_simple = spearmanr(interplay[var], interplay["AP"])
    r_partial, p_partial = partial_spearman(interplay, var, "AP", controls)
    partial_rows.append({
        "variable": var, "rho": r_simple, "p": p_simple,
        "partial_rho": r_partial, "partial_p": p_partial,
        "controls": " + ".join(controls),
    })
pd.DataFrame(partial_rows).set_index("variable").round(3)

# %%
# 12) Per trial: Blank score of the true Blank trials vs the reaction time of
# the report and the arousal rating. A single trial has no AUC: its Blank
# score (trial_score of its TRs, mean over repeats; section 7) is used.
# rt_prompt / response_arousal come from the events (events.tsv of each
# subject, gathered in all_events.csv) and are added to trial_scores.
# rho pooled: all Blank trials together (mixes differences between subjects).
# rho within: both variables ranked within each subject first, so only how a
# trial differs from that subject's other trials counts.
TRIAL_VARS = {
    "rt_prompt": "Reaction time of the report (s)",
    "response_arousal": "Arousal rating (0-100)",
}
trial_events = events.groupby(["subject", "n_trial"])[list(TRIAL_VARS)].first()
trial_events.index = (
    trial_events.index.get_level_values("subject") + "_trial-"
    + trial_events.index.get_level_values("n_trial").astype(str)
)
trial_scores = trial_scores.drop(columns=list(TRIAL_VARS), errors="ignore")
trial_scores = trial_scores.join(trial_events)

blank_trials = trial_scores[trial_scores["target"] == 1]
fig, axes = plt.subplots(1, len(TRIAL_VARS), figsize=(5 * len(TRIAL_VARS), 4))
for ax, (var, label) in zip(axes, TRIAL_VARS.items()):
    t_df = blank_trials[["subject", "score", var]].dropna()
    rho_pooled, p_pooled = spearmanr(t_df[var], t_df["score"])
    ranks = t_df.groupby("subject")[[var, "score"]].rank(pct=True)
    rho_within, p_within = spearmanr(ranks[var], ranks["score"])
    sns.regplot(
        data=t_df, x=var, y="score", ax=ax,
        scatter_kws=dict(s=12, alpha=0.5), line_kws=dict(color="darkblue"),
    )
    ax.axhline(score_threshold, color="gray", ls="--", lw=1)
    ax.set_xlabel(label)
    ax.set_ylabel(f"{pos_class} score of the trial")
    ax.set_title(
        f"pooled rho = {rho_pooled:.2f} (p = {p_pooled:.3f})\n"
        f"within subject rho = {rho_within:.2f} (p = {p_within:.3f})"
        f"\nn = {len(t_df)} {pos_class} trials",
        fontsize=9,
    )
fig.suptitle(f"True {pos_class} trials // {model_title}", fontsize=9)
plt.tight_layout()
plt.show()

trial_scores.head()

# %%
