# %%
from pathlib import Path

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import fcluster, leaves_list, linkage
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import pdist, squareform

project_path = Path("/data/project/mb_decoder/")
data_path = project_path / "data" / "bids" / "mb_decoder"
eegcheck_file = project_path / "data" / "subj_raw" / "EEGcheck.xlsx"
eeg_clean_path = data_path / "derivatives" / "eeg_cleaner"

out_path = project_path / "quality_check" / "eeg_artifact"
out_path.mkdir(parents=True, exist_ok=True)

# %% Load table
df = pd.read_excel(eegcheck_file)
df = df.rename(
    columns={
        "Unnamed: 11": "clusters",
        "Unnamed: 12": "note_1",
        "Unnamed: 13": "note_2",
    }
)
df["subj_num"] = df["subject"].str.replace("sub-", "").astype(int)
# Temperature was not recorded from sub-026 onwards (stored as 0)
for col in ["temp_amp_frontal", "temp_amp_parietal"]:
    df[col] = df[col].replace(0, np.nan)
df_issue = df[df["issue"] == 1]
print(f"{len(df)} subjects, {len(df_issue)} with issue")


def save(fig, name):
    """Save figure as PNG in out_path."""
    fig.tight_layout()
    fig.savefig(out_path / f"{name}.png", dpi=200, bbox_inches="tight")


def bar_counts(ax, series, labels, title, colors=None):
    """Barplot of value counts, ordered and renamed by labels."""
    counts = series.value_counts().reindex(list(labels), fill_value=0)
    sns.barplot(
        x=[labels[k] for k in counts.index], y=counts.values, ax=ax,
        color="steelblue",
    )
    if colors is not None:
        for patch, color in zip(ax.patches, colors):
            patch.set_facecolor(color)
    ax.bar_label(ax.containers[0])
    ax.set_ylabel("n subjects")
    ax.set_title(title)


# %% 1) Issue yes / no
fig, ax = plt.subplots(figsize=(4, 4))
bar_counts(ax, df["issue"], {0: "No issue", 1: "Issue"}, "Artifact presence",
           colors=["tab:green", "steelblue"])
save(fig, "01_issue_count")

# %% 2) Location of the issue (frontal / parietal / both)
location = np.select(
    [
        (df["issue_frontal"] == 1) & (df["issue_parietal"] == 1),
        df["issue_frontal"] == 1,
        df["issue_parietal"] == 1,
    ],
    ["both", "frontal", "parietal"],
    default="none",
)
df["location"] = location
df_issue = df[df["issue"] == 1]

fig, ax = plt.subplots(figsize=(5, 4))
bar_counts(
    ax, df_issue["location"],
    {"frontal": "Frontal only", "parietal": "Parietal only", "both": "Both"},
    f"Artifact location (n={len(df_issue)} with issue)",
)
save(fig, "02_issue_location")

# %% 3) Issue across subject ID (temporal pattern)
loc_colors = {
    "none": "lightgrey", "frontal": "tab:orange",
    "parietal": "tab:blue", "both": "tab:purple",
}
fig, ax = plt.subplots(figsize=(12, 3))
ax.plot(df["subj_num"], df["issue"], color="grey", lw=1, zorder=1)
for loc, color in loc_colors.items():
    sub = df[df["location"] == loc]
    ax.scatter(sub["subj_num"], sub["issue"], color=color, label=loc,
               s=40, zorder=2)
ax.set_xticks(range(1, 53))
ax.tick_params(axis="x", labelsize=7, rotation=90)
ax.set_xlim(0.5, 52.5)
ax.set_yticks([0, 1], ["No issue", "Issue"])
ax.set_xlabel("Subject ID")
ax.legend(title="Location", bbox_to_anchor=(1.01, 1), loc="upper left")
ax.set_title("Artifact across acquisition order")
save(fig, "03_issue_by_subject")

# %% 4) Whole recording affected (only subjects with issue)
fig, ax = plt.subplots(figsize=(4, 4))
bar_counts(
    ax, df_issue["all_recording_lenght_affected"],
    {0: "Partially", 1: "Whole recording"},
    f"Recording affected (n={len(df_issue)})",
)
save(fig, "04_recording_affected")


# %% 5) Issue location vs amplifier (6 or 9)
def crosstab_heatmap(ax, rows, cols, title):
    """Plot contingency table as annotated heatmap."""
    table = pd.crosstab(rows, cols)
    sns.heatmap(table, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax)
    ax.set_title(title)
    return table


df_amp = df.dropna(subset=["amp_frontal", "amp_parietal"])
fig, axes = plt.subplots(1, 2, figsize=(9, 4))
crosstab_heatmap(
    axes[0], df_amp["issue_frontal"].rename("Frontal issue"),
    df_amp["amp_frontal"].astype(int).rename("Frontal amp"),
    "Frontal",
)
crosstab_heatmap(
    axes[1], df_amp["issue_parietal"].rename("Parietal issue"),
    df_amp["amp_parietal"].astype(int).rename("Parietal amp"),
    "Parietal",
)
save(fig, "05_issue_vs_amp")

# Which amplifier was on the affected region, per affected region
affected_amp = pd.concat(
    [
        df_amp.loc[df_amp["issue_frontal"] == 1, "amp_frontal"],
        df_amp.loc[df_amp["issue_parietal"] == 1, "amp_parietal"],
    ]
).astype(int)
fig, ax = plt.subplots(figsize=(4, 4))
bar_counts(ax, affected_amp, {6: "Amp 6", 9: "Amp 9"},
           f"Amplifier on affected region\n(n={len(affected_amp)} regions)")
save(fig, "05b_amp_on_affected_region")

# Was the affected amplifier the bottom one? One row per subject with issue
df_iss = df[df["issue"] == 1]
affected_amps = df_iss.apply(
    lambda r: {int(r[f"amp_{region}"]) for region in ["frontal", "parietal"]
               if r[f"issue_{region}"] == 1},
    axis=1,
)
bottom = df_iss["bottom_amp"]
on_bottom = np.select(
    [bottom.isna(), affected_amps.map(len) == 2,
     [b in a for a, b in zip(affected_amps, bottom)]],
    ["unknown", "both", "bottom"],
    default="other",
)
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
bar_counts(
    axes[0], pd.Series(on_bottom),
    {"bottom": "Bottom amp", "other": "Other amp", "both": "Both amps",
     "unknown": "Unknown"},
    f"Affected amplifier (n={len(df_iss)} subjects with issue)",
    colors=["tab:red", "steelblue", "tab:purple", "lightgrey"],
)
# One row per affected amp (subjects with both amps affected count twice);
# subjects without bottom_amp are left out
amp_pos = pd.DataFrame(
    [{"amp": amp, "position": "bottom" if amp == b else "top"}
     for amps, b in zip(affected_amps, bottom) if not np.isnan(b)
     for amp in amps]
)
crosstab_heatmap(
    axes[1],
    amp_pos["position"].rename("Position of affected amp"),
    amp_pos["amp"].rename("Affected amp"),
    f"Affected amp vs position (n={len(amp_pos)} amps [subjects with bot])",
)
save(fig, "05c_bottom_amp_on_affected_region")

# %% 6a) Amplifier temperature vs issue
fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
for ax, region in zip(axes, ["frontal", "parietal"]):
    temp, issue = f"temp_amp_{region}", f"issue_{region}"
    sub = df.dropna(subset=[temp])
    sns.boxplot(data=sub, x=issue, y=temp, ax=ax, color="lightgrey",
                showfliers=False)
    sns.stripplot(data=sub, x=issue, y=temp, ax=ax, color="black", size=5)
    n = sub[issue].value_counts().reindex([0, 1], fill_value=0)
    ax.set_xticks([0, 1], [f"No issue\n(n={n[0]})", f"Issue\n(n={n[1]})"])
    ax.set_xlabel("")
    ax.set_ylabel("Temperature")
    ax.set_title(f"{region.capitalize()} amp")
save(fig, "06a_temperature_vs_issue")

# %% 6b) Cap size vs issue
df_cap = df.dropna(subset=["cap_size"])
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for ax, issue in zip(axes, ["issue", "issue_frontal", "issue_parietal"]):
    crosstab_heatmap(
        ax, df_cap["cap_size"].astype(int).rename("Cap size"),
        df_cap[issue], issue,
    )
save(fig, "06b_capsize_vs_issue")

# %% 7) Electrode clusters
# Montage positions with the channels actually recorded
vhdr = next(data_path.glob("sub-*/eeg/*_eeg.vhdr"))
info = mne.io.read_raw_brainvision(vhdr, preload=False, verbose=False).info
info.set_montage("standard_1005", on_missing="ignore")
info = mne.pick_info(
    info, mne.pick_types(info, eeg=True, exclude=[]),
)
info = mne.pick_info(
    info, [i for i, ch in enumerate(info["chs"])
           if not np.isnan(ch["loc"][:3]).any()],
)
ch_lookup = {ch.lower(): ch for ch in info.ch_names}

# 2D sensor positions as drawn by MNE on the head outline
_fig, _ax = plt.subplots()
mne.viz.plot_sensors(info, kind="topomap", axes=_ax, show=False)
sensor_xy = np.asarray(_ax.collections[0].get_offsets())
plt.close(_fig)


def draw_cap(ax, highlight=(), values=None, hl_values=None, cmap="Reds"):
    """Draw cap with all sensors; circle, bold and link highlighted ones.

    If values is given, all sensors are coloured by it instead. If
    hl_values (dict channel -> 0..1) is given, highlighted sensors are
    filled with that value.
    """
    mne.viz.plot_sensors(info, kind="topomap", axes=ax, show=False)
    ax.collections[0].set_visible(False)
    is_hl = np.isin(info.ch_names, list(highlight))
    if values is None:
        ax.scatter(*sensor_xy[~is_hl].T, s=8, c="grey", zorder=2)
    else:
        sc = ax.scatter(*sensor_xy.T, s=120, c=values, cmap=cmap,
                        vmin=0, vmax=1, edgecolor="grey", zorder=2)
    if is_hl.sum() > 1:
        # Minimum spanning tree linking the highlighted sensors
        xy = sensor_xy[is_hl]
        mst = minimum_spanning_tree(squareform(pdist(xy))).tocoo()
        for i, j in zip(mst.row, mst.col):
            ax.plot(*xy[[i, j]].T, color="red", lw=1.5, alpha=0.6,
                    zorder=1)
    if is_hl.any():
        hl_names = np.array(info.ch_names)[is_hl]
        face = ("mistyrose" if hl_values is None else
                [plt.get_cmap(cmap)(hl_values[ch]) for ch in hl_names])
        ax.scatter(*sensor_xy[is_hl].T, s=90, facecolor=face,
                   edgecolor="red", lw=1.5, zorder=3)
    for name, (x, y), hl in zip(info.ch_names, sensor_xy, is_hl):
        ax.text(x, y + 0.006, name, ha="center", va="bottom",
                fontsize=6 if hl else 5,
                fontweight="bold" if hl else "normal",
                color="darkred" if hl else "dimgrey", zorder=4)
    return None if values is None else sc


# Parse clusters of subjects coded with issue == 1 only. Names are
# matched case-insensitively; free-text notes are kept aside.
records, notes = [], []
for _, row in df[df["issue"] == 1].dropna(subset=["clusters"]).iterrows():
    for raw in row["clusters"].split(","):
        elecs = [e.strip().lower() for e in raw.split("_")]
        if all(e in ch_lookup for e in elecs):
            records.append({
                "subject": row["subject"],
                "cluster": frozenset(ch_lookup[e] for e in elecs),
            })
        else:
            notes.append((row["subject"], raw.strip()))
df_clusters_all = pd.DataFrame(records)
print("Unparsed notes:", *notes, sep="\n  ")

# Clusters that do not look like the artifact (scattered electrodes or
# not matching the coded location) are left out of the cluster plots
exclude_clusters = [
    "PO7_FT10_Fz",  # sub-052, scattered over the head
    "Pz_Oz",  # sub-019, coded frontal only
    "FT10_FT8",  # sub-050
    "C1_CP3_CP5_P5_P7_PO7_TP7_TP9",  # C1 far from the rest (typo?)
]
exclude_clusters = {frozenset(c.split("_")) for c in exclude_clusters}
MIN_ELECTRODES = 4  # smaller clusters are left out
df_clusters = df_clusters_all[
    ~df_clusters_all["cluster"].isin(exclude_clusters)
    & (df_clusters_all["cluster"].map(len) >= MIN_ELECTRODES)
].reset_index(drop=True)
print(f"Excluded {len(df_clusters_all) - len(df_clusters)} clusters")

unique_clusters = (
    df_clusters.groupby("cluster")["subject"].apply(list)
    .reset_index().assign(n=lambda d: d["subject"].str.len())
    .sort_values("n", ascending=False).reset_index(drop=True)
)
unique_clusters["label"] = [f"C{i + 1}" for i in range(len(unique_clusters))]

# Merge clusters that largely overlap (Jaccard >= MIN_JACCARD, e.g. all
# electrodes shared but one or two)
MIN_JACCARD = 0.6
sets = unique_clusters["cluster"].tolist()
jacc = np.array([[len(a & b) / len(a | b) for b in sets] for a in sets])
link = linkage(squareform(1 - jacc, checks=False), method="average")
unique_clusters["group"] = fcluster(link, t=1 - MIN_JACCARD,
                                    criterion="distance")
print(f"{len(df_clusters)} clusters, {len(unique_clusters)} unique, "
      f"{unique_clusters['group'].nunique()} groups")
for _, r in unique_clusters.iterrows():
    print(f"G{r['group']} {r['label']} (n={r['n']}): "
          f"{'_'.join(sorted(r['cluster']))}  <- {', '.join(r['subject'])}")
unique_clusters.assign(
    cluster=lambda d: d["cluster"].map(lambda c: "_".join(sorted(c))),
    subject=lambda d: d["subject"].str.join(","),
).to_csv(out_path / "07_unique_clusters.csv", index=False)

# %% 7b) How often each electrode is affected (across issue subjects)
n_subj = df_clusters["subject"].nunique()
elec_count = pd.Series(0, index=info.ch_names)
for _, grp in df_clusters.groupby("subject"):
    elec_count[list(frozenset().union(*grp["cluster"]))] += 1
fig, ax = plt.subplots(figsize=(7, 6))
sc = draw_cap(ax, values=elec_count.values / n_subj)
fig.colorbar(sc, ax=ax, label="Proportion of subjects with issue")
ax.set_title(f"Electrodes affected (n={n_subj} subjects)")
save(fig, "07b_electrode_frequency_topomap")

# %% 7c) Merged cluster groups on the cap
# Electrode colour: proportion of the group's subjects with it flagged
groups = []
for g, grp in unique_clusters.groupby("group"):
    subjects = sorted(set().union(*grp["subject"]))
    elec_n = pd.Series(0, index=info.ch_names)
    for subj in subjects:
        subj_clusters = grp.loc[grp["subject"].map(lambda s: subj in s),
                                "cluster"]
        elec_n[list(frozenset().union(*subj_clusters))] += 1
    elec_n = elec_n[elec_n > 0]
    groups.append({"group": g, "subjects": subjects,
                   "labels": ", ".join(grp["label"]),
                   "prop": (elec_n / len(subjects)).to_dict()})
groups = sorted(groups, key=lambda d: -len(d["subjects"]))

n_cols = min(3, len(groups))
n_rows = int(np.ceil(len(groups) / n_cols))
fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 5.5 * n_rows),
                         squeeze=False, layout="constrained")
for ax in axes.flat[len(groups):]:
    ax.set_axis_off()
for ax, grp in zip(axes.flat, groups):
    draw_cap(ax, highlight=list(grp["prop"]), hl_values=grp["prop"])
    subjects = "\n".join(
        ", ".join(grp["subjects"][i:i + 4])
        for i in range(0, len(grp["subjects"]), 4)
    )
    ax.set_title(f"n={len(grp['subjects'])} subjects ({grp['labels']})"
                 f"\n{subjects}", fontsize=8)
fig.colorbar(plt.cm.ScalarMappable(cmap="Reds",
                                   norm=plt.Normalize(0, 1)),
             ax=axes, shrink=0.6, label="Proportion of subjects in group")
fig.suptitle(f"Electrode cluster groups (subjects with issue, clusters "
             f"with Jaccard ≥ {MIN_JACCARD} merged)")
# constrained layout handles the colorbar, so skip save()'s tight_layout
fig.savefig(out_path / "07c_cluster_groups_topomap.png", dpi=200,
            bbox_inches="tight")


# %% 8) Median PSD per group (task-ES)
task = "ES"
FMIN, FMAX = 1, 100

# Affected channels of each issue subject (clusters kept above)
affected_by_subj = {
    subj: sorted(frozenset().union(*grp["cluster"]))
    for subj, grp in df_clusters.groupby("subject")
}
psd_group = {"no issue (all channels)": {}, "issue (affected)": {}}
for _, row in df.iterrows():
    subj_id = row["subject"]
    if row["issue"] == 1 and subj_id not in affected_by_subj:
        continue
    fname = (eeg_clean_path / subj_id / "eeg"
             / f"{subj_id}_task-{task}_desc-fmriClean_eeg.fif")
    if not fname.exists():
        print(f"Missing {fname}")
        continue
    raw = mne.io.read_raw_fif(fname, preload=False, verbose=False)
    spectrum = raw.compute_psd(
        method="welch", fmin=FMIN, fmax=FMAX,
        n_fft=int(4 * raw.info["sfreq"]), verbose=False,
    )
    psd = pd.DataFrame(spectrum.get_data(), index=raw.ch_names,
                       columns=spectrum.freqs)
    if row["issue"] == 0:
        psd_group["no issue (all channels)"][subj_id] = psd.mean()
    else:
        affected = affected_by_subj[subj_id]
        psd_group["issue (affected)"][subj_id] = psd.loc[affected].mean()

group_colors = {"no issue (all channels)": "black",
                "issue (affected)": "tab:red"}
fig, ax = plt.subplots(figsize=(12, 4))
for label, psds in psd_group.items():
    psd_df = pd.DataFrame(psds)
    freqs = psd_df.index.values
    ax.semilogy(freqs, psd_df.median(axis=1), color=group_colors[label],
                lw=1.5, label=f"{label}, n={psd_df.shape[1]}")
    ax.fill_between(freqs, psd_df.quantile(0.25, axis=1),
                    psd_df.quantile(0.75, axis=1),
                    color=group_colors[label], alpha=0.15)
ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel("PSD (V²/Hz)")
ax.set_title(f"Median PSD per group, task-{task} "
             "(shaded: interquartile range)")
ax.legend()
save(fig, "08_psd_groups")

# %%
plt.show()
