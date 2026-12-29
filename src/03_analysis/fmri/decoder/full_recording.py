#%%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from pathlib import Path
from scipy.stats import wilcoxon
from scipy.stats import t as stats_t

TR = 1.5
target = 'BlankvsMS'
cv = 'loso'
window_start = -10
window_end = 0
model = 'logithc' #'logithc'
features = 'DISTANCESLOSO_GSbrain' #'IPCnoLowOrdernoGSR' # 'IPCnoLowOrder_GSbrain_DISTANCESLOSO_BOLD'
# Plot options of the full-recording timeline (section 1)
# show_arousal: draw the arousal rating (0-100 scaled to 0-1) as a red step
#   line over the session
# split_rows: split each subject in rows of ROW_MIN minutes (False = one
#   row with the whole recording)
show_arousal = False
split_rows = False

data_path = Path(f"/data/project/mb_decoder/output/03_analysis/decoder/cv_{cv}")
file_name = (
    f"model-{model}_target-{target}_window-{window_start}-{window_end}_"
    f"features-{features}_fullrecording_predictions.csv"
)
print(file_name)

# One row per TR of the whole recording, scored by the model trained on the
# other subjects (LOSO). in_analysis = TR inside the trained window.
df = pd.read_csv(data_path / file_name, sep=";", index_col=0)

# Blank = class 1 (first class of the target name): proba_p1 = P(Blank).
# Models without predict_proba only have the decision score.
pos_class = target.split("vs")[0]
if "proba_p1" in df.columns:
    score_col, score_threshold = "proba_p1", 0.5
else:
    score_col, score_threshold = "decision_p0", 0.0
score_label = f"{pos_class} score ({score_col})"

# Acquisition time of each TR (minutes from the start of the run)
df["time_min"] = df["timepoint"] * TR / 60
# Probe onset of each trial (s): TR time - seconds_to_probe of that TR
df["probe_s"] = df["timepoint"] * TR - df["seconds_to_probe"]

# Mental state report of each trial, with its start (first TR) and probe
# onset
trials = df.groupby(["subject", "n_trial"]).agg(
    start_s=("timepoint", "min"),
    probe_s=("probe_s", "median"),
    report=("response_prompt", "first"),
    arousal=("response_arousal", "first"),
).reset_index()
trials["start_s"] *= TR

REPORT_COLORS = {
    "Blank": "gold",
    "Thought": "tab:blue",
    "Sensation": "tab:green",
    "Sleep": "tab:red",
}
model_title = f"Model = {model}, Features = {features}, CV = {cv}"

# %%
# 1) Per subject: Blank score at every TR over the whole acquisition (one
# row, or rows of ROW_MIN minutes with split_rows). Each trial is shaded
# with the color of its report, from its first TR to the probe onset
# (light), darker over the analysis window [window_start, window_end] s. The
# unshaded gaps are the probe/response periods.
# show_arousal: arousal rating of each trial (0-100 scaled to 0-1, same y
# axis as the score) as a continuous step line: each rating holds from the
# start of its trial to the start of the next one.
TRIAL_ALPHA = 0.12
WINDOW_ALPHA = 0.45
ROW_MIN = 15
AROUSAL_COLOR = "red"
x_max = df["time_min"].max()
n_rows = int(np.ceil(x_max / ROW_MIN)) if split_rows else 1
row_width = ROW_MIN if split_rows else x_max


def plot_subject(subject):
    """Blank score over the acquisition, trials shaded by report."""
    s_df = df[df["subject"] == subject].sort_values("timepoint")
    s_trials = trials[trials["subject"] == subject]
    fig, axes = plt.subplots(
        n_rows, 1, figsize=(16, max(3.5, 2.6 * n_rows)), sharey=True,
        squeeze=False,
    )
    # Arousal step line: one value per trial from its start, last value held
    # until the end of the subject's recording
    arousal_x = np.append(
        s_trials["start_s"].to_numpy() / 60, s_df["time_min"].max()
    )
    arousal_y = np.append(
        s_trials["arousal"].to_numpy(), s_trials["arousal"].iloc[-1]
    ) / 100
    for i_row, ax in enumerate(axes[:, 0]):
        for _, trial in s_trials.iterrows():
            color = REPORT_COLORS.get(trial["report"], "gray")
            ax.axvspan(
                trial["start_s"] / 60, trial["probe_s"] / 60,
                color=color, alpha=TRIAL_ALPHA, lw=0,
            )
            ax.axvspan(
                (trial["probe_s"] + window_start) / 60,
                (trial["probe_s"] + window_end) / 60,
                color=color, alpha=WINDOW_ALPHA, lw=0,
            )
        ax.plot(s_df["time_min"], s_df[score_col], color="black", lw=0.8)
        if show_arousal:
            ax.step(
                arousal_x, arousal_y, where="post", color=AROUSAL_COLOR, lw=1.5,
            )
        ax.axhline(score_threshold, color="gray", ls="--", lw=1)
        ax.set_xlim(i_row * row_width, (i_row + 1) * row_width)
        ax.set_ylabel(score_label, fontsize=8)
    axes[-1, 0].set_xlabel("Acquisition time (min)")

    counts = s_trials["report"].value_counts()
    handles = [
        Patch(color=c, alpha=WINDOW_ALPHA, label=f"{r} (n={counts.get(r, 0)})")
        for r, c in REPORT_COLORS.items()
    ]
    if show_arousal:
        handles.append(
            Line2D([], [], color=AROUSAL_COLOR, lw=1.5, label="arousal / 100")
        )
    axes[0, 0].legend(
        handles=handles, loc="upper left", bbox_to_anchor=(1.0, 1.0),
        fontsize=8, frameon=False,
    )
    fig.suptitle(f"{subject} // {model_title}", fontsize=10)
    plt.tight_layout()
    plt.show()


for subject in sorted(df["subject"].unique()):
    plot_subject(subject)

# %%
# 2) Per subject: probe-locked Blank score, one panel per report. x = time
# to the probe onset (s), from LOCK_START s before the probe to LOCK_END s
# after it (probe/response TRs; the response period is longer when the
# participant answered slowly, up to ~2 min, so it is cut). Thin lines =
# single trials; thick line = mean +/- SD over trials, in TR-wide bins
# aligned on the probe (each trial has at most one TR per bin). Gray =
# analysis window.
LOCK_START, LOCK_END = -30, 10
df["probe_bin"] = np.floor(df["seconds_to_probe"] / TR) * TR + TR / 2
x_lim = (LOCK_START, LOCK_END)


def plot_probe_locked(subject):
    """Probe-locked Blank score per report for one subject."""
    s_df = df[
        (df["subject"] == subject)
        & df["seconds_to_probe"].between(LOCK_START, LOCK_END)
    ]
    fig, axes = plt.subplots(
        1, len(REPORT_COLORS), figsize=(4 * len(REPORT_COLORS), 3.2),
        sharex=True, sharey=True,
    )
    for ax, (report, color) in zip(axes, REPORT_COLORS.items()):
        r_df = s_df[s_df["response_prompt"] == report]
        ax.axvspan(window_start, window_end, color="gray", alpha=0.15, lw=0)
        ax.axvline(0, color="black", lw=0.8)
        ax.axhline(score_threshold, color="gray", ls="--", lw=1)
        for _, t_df in r_df.groupby("n_trial"):
            t_df = t_df.sort_values("seconds_to_probe")
            ax.plot(
                t_df["seconds_to_probe"], t_df[score_col],
                color=color, lw=1.2, alpha=0.5,
            )
        if len(r_df):
            stats = r_df.groupby("probe_bin")[score_col].agg(["mean", "std"])
            ax.plot(stats.index, stats["mean"], color="black", lw=2)
            ax.fill_between(
                stats.index, stats["mean"] - stats["std"],
                stats["mean"] + stats["std"], color=color, alpha=0.3, lw=0,
            )
        ax.set_title(f"{report} (n={r_df['n_trial'].nunique()})", fontsize=10)
        ax.set_xlim(x_lim)
        ax.set_xlabel("Time to probe (s)")
    axes[0].set_ylabel(score_label)
    fig.suptitle(f"{subject} // {model_title}", fontsize=10)
    plt.tight_layout()
    plt.show()


for subject in sorted(df["subject"].unique()):
    plot_probe_locked(subject)

# %%
# 3) Group: probe-locked Blank score, subjects as the unit. Each subject is
# averaged first (per report and TR-wide bin), so every subject weighs the
# same no matter how many trials it has.
# Left: mean +/- SEM over subjects, one line per report.
# Right: Blank - NEG_REPORTS (trials pooled per subject), mean and 95 % CI
# (t) over the subjects that have both. The difference is ~0 far from the
# probe if the model tracks the report and not the subject or the task.
# The table: the same difference averaged within segments of the trial,
# Wilcoxon signed-rank test over subjects.
NEG_REPORTS = ["Thought", "Sensation"]
neg_name = "/".join(NEG_REPORTS)
SEGMENTS = [(-30, -20), (-20, -10), (window_start, window_end), (0, 10)]

lock_df = df[df["seconds_to_probe"].between(LOCK_START, LOCK_END)]
subj_report = (
    lock_df.groupby(["subject", "response_prompt", "probe_bin"])[score_col]
    .mean()
    .rename("score")
    .reset_index()
)
blank = (
    lock_df[lock_df["response_prompt"] == pos_class]
    .groupby(["subject", "probe_bin"])[score_col].mean()
)
neg = (
    lock_df[lock_df["response_prompt"].isin(NEG_REPORTS)]
    .groupby(["subject", "probe_bin"])[score_col].mean()
)
diff = (blank - neg).dropna().rename("diff").reset_index()

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4))
for report, color in REPORT_COLORS.items():
    stats = (
        subj_report[subj_report["response_prompt"] == report]
        .groupby("probe_bin")["score"].agg(["mean", "sem", "count"])
    )
    n_subj = subj_report.loc[
        subj_report["response_prompt"] == report, "subject"
    ].nunique()
    ax1.plot(
        stats.index, stats["mean"], color=color, lw=2,
        label=f"{report} (n={n_subj} subj.)",
    )
    ax1.fill_between(
        stats.index, stats["mean"] - stats["sem"],
        stats["mean"] + stats["sem"], color=color, alpha=0.25, lw=0,
    )
ax1.set_ylabel(f"{score_label}\nmean ± SEM over subjects")
ax1.legend(fontsize=8, frameon=False)

d_stats = diff.groupby("probe_bin")["diff"].agg(["mean", "sem", "count"])
half_ci = d_stats["sem"] * stats_t.ppf(0.975, d_stats["count"] - 1)
ax2.plot(d_stats.index, d_stats["mean"], color="black", lw=2)
ax2.fill_between(
    d_stats.index, d_stats["mean"] - half_ci, d_stats["mean"] + half_ci,
    color="black", alpha=0.2, lw=0,
)
ax2.axhline(0, color="gray", ls="--", lw=1)
ax2.set_ylabel(f"{pos_class} - {neg_name}\nmean ± 95% CI over subjects")
ax2.set_title(f"n = {diff['subject'].nunique()} subjects", fontsize=9)

for ax in (ax1, ax2):
    ax.axvspan(window_start, window_end, color="gray", alpha=0.15, lw=0)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlim(x_lim)
    ax.set_xlabel("Time to probe (s)")
fig.suptitle(f"Group, probe-locked // {model_title}", fontsize=10)
plt.tight_layout()
plt.show()

# Difference per segment: TRs of the segment averaged per subject
seg_rows = []
for seg_start, seg_end in SEGMENTS:
    in_seg = lock_df[
        (lock_df["seconds_to_probe"] >= seg_start)
        & (lock_df["seconds_to_probe"] < seg_end)
    ]
    seg_diff = (
        in_seg[in_seg["response_prompt"] == pos_class]
        .groupby("subject")[score_col].mean()
        - in_seg[in_seg["response_prompt"].isin(NEG_REPORTS)]
        .groupby("subject")[score_col].mean()
    ).dropna()
    seg_rows.append({
        "segment (s)": f"[{seg_start}, {seg_end})",
        f"{pos_class} - {neg_name}": seg_diff.mean(),
        "sem": seg_diff.sem(),
        "p (Wilcoxon)": wilcoxon(seg_diff).pvalue,
        "n subjects": len(seg_diff),
    })
pd.DataFrame(seg_rows).set_index("segment (s)").round(4)

# %%
