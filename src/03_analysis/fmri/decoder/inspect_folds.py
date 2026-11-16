#%%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import (
    roc_auc_score,
    balanced_accuracy_score,
    accuracy_score,
    recall_score,
    precision_score,
)

TR = 1.5
target = 'BlankvsMS'
cv = 'kfold'
# dimred = args.dimred (eventually)
window_start = -10
window_end = 0
model = 'gsridge'
features = 'IPCnoLowOrder'
confounds =None #'subject' # None  # or 'subject' for the --confounds subject models
#'IPCnoLowOrder'
#'GRAPHipc_EFFICIENCYWEIP02_GRAPHipc_COMMUNITYLOUVAIN_GRAPHipc_DENSITYUNDSIGN_GSbrain_DISTANCES_distance'#'DISTANCES_distance' #'IPCnoLowOrder'

data_path = Path(f"/data/project/mb_decoder/output/03_analysis/decoder/cv_{cv}")
confounds_suffix = f"_confounds-{confounds}" if confounds else ""
model_name = f"model-{model}_target-{target}_window-{window_start}-{window_end}_features-{features}{confounds_suffix}_fold_predictions.csv"

raw_df = pd.read_csv(data_path / model_name, sep=";", index_col=0)
# One column per CV repeat R (every sample is in a test fold once per repeat,
# so each column holds that sample's out-of-sample output in repeat R):
# predict_repeatR_p0 = predicted label (1 = pos_label)
# proba_repeatR_p0 = P(classes_[0])
# proba_repeatR_p1 = P(classes_[1])
# decision_repeatR_p0 = signed decision score
#       > 0 means the model predicts classes_[1]
#       < 0 means it predicts classes_[0]
# fold_repeatR = test fold of the sample in repeat R

# Continuous score of the positive class used for plots and AUC. Models
# without predict_proba (e.g. ridge) only have the decision score.
if "proba_repeat0_p1" in raw_df.columns:
    score_template = "proba_repeat{}_p1"
else:
    score_template = "decision_repeat{}_p0"
print(f"Using '{score_template.format('R')}' as positive-class score")

trial_col = "trial_group"
repeats = sorted(
    int(c.removeprefix("predict_repeat").removesuffix("_p0"))
    for c in raw_df.columns
    if c.startswith("predict_repeat")
)
print(f"{len(repeats)} repeat(s)")

# Long format: one row per sample (TR) and repeat, with that repeat's fold,
# score (decision score or P(pos_label), not averaged) and predicted label.
# Older files only have "fold" (single repeat).
meta_cols = [
    "subject", "timepoint", "n_trial", "seconds_to_probe", trial_col, "target"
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
    ax.set_xlim(window_start, window_end)
    ax.set_xticks(range(window_start, window_end + 1))
    ax.legend()
    ax.set_title(
        f"target == {target}: {t_df[trial_col].nunique()} trials x "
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
    g.figure.suptitle(f"target == {target}", y=1.01)
    plt.show()


# %%
# 1) Prediction over the window for target == 1 (Pos_label = MB **depending on the model)
plot_trials(long_df, target=1)

# %%
# 2) Prediction over the window for target == 0
plot_trials(long_df, target=0)

# %% 3) Trial summary of predictions, per repeat (folds differ by repeat)
summary = long_df.groupby(["repeat", trial_col]).agg(
    subject=("subject", "first"),
    fold=("fold", "first"),
    target=("target", "first"),
    score=("score", "max"),
    # any "1" predicted within the trial -> 1
    predict=("predict", "max"),
).reset_index()

# %% 4) Trial-level metrics: one value per repeat, then mean and std
def trial_metrics(t_summary):
    y_true = t_summary["target"]
    y_pred = t_summary["predict"]
    return pd.Series(
        {
            "auc": roc_auc_score(y_true, t_summary["score"]),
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
                "auc": roc_auc_score(t_df["target"], t_df["score"]),
                "balanced_accuracy": balanced_accuracy_score(
                    t_df["target"], t_df["predict"]
                ),
                "recall": recall_score(t_df["target"], t_df["predict"]),
                "precision": precision_score(t_df["target"], t_df["predict"]),
            }
        )
    return pd.DataFrame(rows)


scores = pd.concat(
    [split_scores(long_df, "timepoint"), split_scores(summary, "trial")]
).melt(
    id_vars=["repeat", "fold", "level"], var_name="metric", value_name="score"
)

#%%
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 4))

for ax, metrics, chance in [
    (ax1, ["auc", "balanced_accuracy"], 0.5),
    (ax2, ["recall", "precision"],      0.2),
]:
    subset = scores[scores["metric"].isin(metrics)]
    sns.boxplot(data=subset, x="metric", y="score", hue="level", ax=ax)
    sns.stripplot(
        data=subset, x="metric", y="score", hue="level", dodge=True,
        palette="dark:k", size=4, legend=False, ax=ax,
    )
    ax.axhline(chance, color="gray", ls="--", lw=1)
ax1.set_ylabel("score")
ax2.set_ylabel("")
plt.suptitle(
    f"One score per repeat and fold // Model = {model}, Features = {features}"
    f"{f', Confounds = {confounds}' if confounds else ''}"
)
scores.groupby(["metric", "level"])["score"].describe()
# %%
