# %% Initialization
from itertools import groupby
from pathlib import Path

import datatable as dt
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

project_path = Path("/data/project/mb_decoder/")
data_path = project_path / "data" / "bids" / "mb_decoder" / "derivatives" / "features"
out_path = project_path / "quality_check" / "distances"
out_path.mkdir(parents=True, exist_ok=True)

# Same subset as 01_train.py --window -10 0 with MB (Blank), Sensation, Thought
window_start, window_end = -10, 0
classes = ["Blank", "Sensation", "Thought"]

dist_cols = [
    "distance_visual",
    "distance_dmn_anticorrelation",
    "distance_none_to_none",
    "distance_hyperconnectivity",
]
cluster_names = [c.replace("distance_", "") for c in dist_cols]

# Color follows the entity: clusters use slots 1-4, classes use slots 5-7
cluster_colors = ["#f714f4", "#0026ff", "#4ed500", "#edd500"]

def save(fig, name):
    """Save figure as PNG in out_path."""
    fig.tight_layout()
    fig.savefig(out_path / f"{name}.png", dpi=200, bbox_inches="tight")


def clean_axes(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="0.9", linewidth=0.8)
    ax.set_axisbelow(True)


# %% Load and filter (same steps as 01_train.py)
df = dt.fread(data_path / "DISTANCES.jay").to_pandas()

# Keep subjects that have at least one Blank report
has_target = df["response_prompt"].eq("Blank").groupby(df["subject"]).transform("any")
df = df[has_target]
df = df[
    (df["seconds_to_probe"] >= window_start)
    & (df["seconds_to_probe"] <= window_end)
]
df = df[df["response_prompt"].isin(classes)].copy()
df["cluster"] = df["cluster_assignments"].map(dict(enumerate(cluster_names)))
trial_id = (
    df["subject"].astype(str) + "_trial-" + df["n_trial"].astype(str)
)
groups_col = "trial_group"
df[groups_col] = trial_id

# One row per trial: mean of its TRs (as 01_train.py --aggregate trial)
df_agg = df.groupby(groups_col)[dist_cols].mean().reset_index()
#%%
## 1) Histogram of distances by cluster (by TR and aggregated by trial)
for data, unit in [(df, "TR"), (df_agg, "trial")]:
    fig, axes = plt.subplots(1, len(dist_cols), figsize=(14, 3.5), sharey=True)
    for ax, d, k, col in zip(axes, dist_cols, cluster_names, cluster_colors):
        ax.hist(data[d], bins=40, color=col)
        ax.set_title(k)
        ax.set_xlabel("Distance to centroid")
        clean_axes(ax)
    axes[0].set_ylabel(f"Number of {unit}s")
    fig.suptitle(
        f"Distance to each cluster centroid (per {unit}, n={len(data)})"
    )
# %%
## 2) Paired distances per TR: is one centroid always the closest?
# Each line is one TR (its 4 distances), colored by its closest centroid.
# Relative = distance - mean of the 4 distances of the TR (removes the level,
# keeps the ranking used by the argmin)
dist = df[dist_cols].to_numpy()
closest = dist.argmin(axis=1)
rng = np.random.default_rng(0)
idx = rng.choice(len(dist), size=min(300, len(dist)), replace=False)
x = np.arange(len(dist_cols))

fig, axes = plt.subplots(1, 3, figsize=(15, 4),
                         gridspec_kw={"width_ratios": [2, 2, 1]})
for ax, vals, label in [
    (axes[0], dist, "Distance"),
    (axes[1], dist - dist.mean(axis=1, keepdims=True), "Distance - TR mean"),
]:
    for i in idx:
        ax.plot(x, vals[i], color=cluster_colors[closest[i]], alpha=0.15,
                linewidth=0.8)
    ax.boxplot(vals, positions=x, widths=0.4, showfliers=False,
               medianprops={"color": "black"})
    ax.set_xticks(x, cluster_names, rotation=30)
    ax.set_ylabel(label)
    clean_axes(ax)
axes[1].axhline(0, color="0.4", linewidth=1, linestyle="--")

# Fraction of TRs where each centroid is the closest
frac = np.bincount(closest, minlength=len(dist_cols)) / len(closest)
axes[2].bar(cluster_names, frac, color=cluster_colors, width=0.7)
axes[2].tick_params(axis="x", rotation=30)
axes[2].set_ylabel("Fraction of TRs closest")
clean_axes(axes[2])
fig.suptitle(f"Distances per TR (all TRs, n={len(dist)}; "
             f"{len(idx)} lines shown)")
# %%
## 3) Cluster assignment per TR and per trial
# Fraction of TRs of each trial assigned to each cluster (0 if absent)
frac_trial = (
    df.groupby(groups_col)["cluster"]
    .value_counts(normalize=True)
    .unstack(fill_value=0)
    .reindex(columns=cluster_names, fill_value=0)
)
# Mode = cluster with the most TRs (ties -> first in cluster_names)
mode_trial = frac_trial.idxmax(axis=1)
n_ties = (frac_trial.eq(frac_trial.max(axis=1), axis=0).sum(axis=1) > 1).sum()
print(f"Trials with tied mode: {n_ties} / {len(frac_trial)}")

fig, axes = plt.subplots(1, 2, figsize=(11, 4))

# 3.1) Overall: per-trial fraction of TRs in each cluster
bp = axes[0].boxplot([frac_trial[k] for k in cluster_names], widths=0.6,
                     patch_artist=True, medianprops={"color": "black"})
for patch, col in zip(bp["boxes"], cluster_colors):
    patch.set_facecolor(col)
    patch.set_alpha(0.6)
axes[0].set_xticks(np.arange(1, len(cluster_names) + 1), cluster_names,
                   rotation=30)
axes[0].set_ylabel("Fraction of TRs in trial")
axes[0].set_title(f"Cluster assignment per TR (n={len(df)} TRs)")
clean_axes(axes[0])

# 3.2) Per trial: mode cluster
mode_frac = mode_trial.value_counts(normalize=True).reindex(cluster_names,
                                                             fill_value=0)
axes[1].bar(cluster_names, mode_frac, color=cluster_colors, width=0.7)
axes[1].tick_params(axis="x", rotation=30)
axes[1].set_ylabel("Fraction of trials")
axes[1].set_title(f"Mode cluster per trial (n={len(frac_trial)} trials)")
clean_axes(axes[1])

# 3.3) Temporal trace: cluster assignment over seconds_to_probe, one line per
# trial. Small vertical jitter per trial so overlapping lines stay visible.
jitter = dict(zip(frac_trial.index,
                  rng.uniform(-0.25, 0.25, size=len(frac_trial))))
fig, ax = plt.subplots(figsize=(8, 4))
for trial, sub in df.sort_values("seconds_to_probe").groupby(groups_col):
    ax.plot(sub["seconds_to_probe"],
            sub["cluster_assignments"] + jitter[trial],
            color="0.3", alpha=0.1, linewidth=0.8, marker="o", markersize=2)
ax.set_yticks(np.arange(len(cluster_names)), cluster_names)
for tick, col in zip(ax.get_yticklabels(), cluster_colors):
    tick.set_color(col)
ax.set_xlim(window_start - 0.5, window_end + 0.5)
ax.set_xlabel("Seconds to probe")
ax.set_ylabel("Cluster assignment")
ax.set_title(f"Cluster assignment over time ({len(frac_trial)} trials)")
clean_axes(ax)
# %%
