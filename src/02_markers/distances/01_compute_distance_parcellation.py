# %% Initialization
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import normalize
import datatable as dt

centroids_path = Path(
    "/data/project/self_caught_mb/results/kmeans_SDC/corrected/rest-separate/cosine"
)
data_path = Path(
    "/data/project/mb_decoder/data/bids/mb_decoder/derivatives/features/"
)
IPC = dt.fread(data_path / "IPC.jay")
IPC = IPC.to_pandas().set_index(["subject", "timepoint"])

kmeans = joblib.load(
    centroids_path / "kmeans_rest-separate-p-gs_k4_lag0s_cosine.pkl"
)
#%%
kmeans.cluster_centers_ = kmeans.cluster_centers_.astype(float)
cluster_names = [
    "visual",
    "dmn_anticorrelation",
    "none_to_none",
    "hyperconnectivity",
]
event_cols = [
    "n_trial",
    "event",
    "seconds_to_probe",
    "response_prompt",
    "rt_prompt",
    "response_arousal",
    "rt_arousal",
]

# Remove subcortical ROIs from IPC to match centroids from self-caught
subcortical_rois = {'HIP', 'AMY', 'pTHA', 'aTHA', 'NAc', 'GP', 'PUT', 'CAU'}

def get_both_sides(col):
    left, right = col.split('~')
    tokens = left.split('_')
    for i, t in enumerate(tokens):
        if t in {'LH', 'RH'}:
            left_clean = '_'.join(tokens[i:])
            return left_clean, right
    return None, right

def is_tian_roi(part):
    name = part.split('-')[0].split('_')[-1]
    return name in subcortical_rois

def should_keep(col):
    if '~' not in col:
        return True   # keep non-FC columns (n_trial, event, etc.)

    left, right = col.split('~')

    # Drop self-pairs (diagonal)
    left_clean, right_clean = get_both_sides(col)
    if left_clean == right_clean:
        return False

    # Drop if either side is a Tian ROI
    if is_tian_roi(right):
        return False
    left_roi = left.split('_')[-1]
    if '-' in left_roi and left_roi.split('-')[0] in subcortical_rois:
        return False

    # Drop pure subcortex-subcortex
    if col.startswith('SUBCORTEX_'):
        return False

    return True

keep_cols = [col for col in IPC.columns if should_keep(col)]
IPC_filtered = IPC[keep_cols].copy()
del IPC

print(f"Keeping : {len(keep_cols)}")           # 4950 FC cols + 7 non-FC cols = 4957
print(f"Shape   : {IPC_filtered.shape}")       # (88562, 4957)

# %% ################################
# Match order with self-caught ROIs
#####################################

X_cols = pd.read_parquet(
    "/data/project/self_caught_mb/datasets/derivatives/features_SDC/fc/corrected/fc_filtered_p_0sPostProbe_gs.parquet"
).columns

def to_canonical(col):
    if '~' not in col:
        return None
    left, right = col.split('~')
    tokens = left.split('_')
    for i, t in enumerate(tokens):
        if t in {'LH', 'RH'}:
            left_clean = '_'.join(tokens[i:])
            pair = tuple(sorted([left_clean, right]))
            return f"{pair[0]}~{pair[1]}"
    return None

ipc_fc_cols = [c for c in IPC_filtered.columns if c not in event_cols]
ipc_canonical_map = {to_canonical(c): c for c in ipc_fc_cols}

# X columns are in the same order the centroids were fitted on
x_fc_cols = [c for c in X_cols if '~' in c]
ordered_ipc_cols = [ipc_canonical_map[to_canonical(c)] for c in x_fc_cols]
assert len(ordered_ipc_cols) == kmeans.cluster_centers_.shape[1]

fc_z = np.arctanh(
    np.clip(IPC_filtered[ordered_ipc_cols].to_numpy(np.float64), -0.99999, 0.99999)
)  # Fisher Z-transform

# %% ################################
# Network blocks
#####################################

# Schaefer100x7 order
networks = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default"]

def roi_network(roi):
    return roi.split('_')[1]  # LH_Default_Temp_1 -> Default

# Within-network + every network pair (7 + 21 = 28 blocks)
blocks = {}
for j, col in enumerate(x_fc_cols):
    net_a, net_b = sorted(
        (roi_network(r) for r in col.split('~')), key=networks.index
    )
    if net_a == net_b:
        name = net_a.upper()
    else:
        name = f"{net_a.upper()}_TO_{net_b.upper()}"
    blocks.setdefault(name, []).append(j)

for name, idx in blocks.items():
    print(f"{name:<30} {len(idx)} edges")

# %% ################################
# Distances
#####################################

# Block distances: cosine distance between the sub-vector of each timepoint
# and the same sub-vector of each centroid (both re-normalized within the block)
block_distances = {}
for name, idx in blocks.items():
    x_block = normalize(fc_z[:, idx], axis=1, norm="l2")
    c_block = normalize(kmeans.cluster_centers_[:, idx], axis=1, norm="l2")
    dist = 1 - x_block @ c_block.T  # (n_timepoints, n_clusters)
    for k, cluster in enumerate(cluster_names):
        block_distances[f"{name}_distance_{cluster}"] = dist[:, k]

df_distances = pd.DataFrame(block_distances, index=IPC_filtered.index)
df_distances = df_distances.join(IPC_filtered[event_cols])
print(f"Shape   : {df_distances.shape}")

# %% Save to .jay
print("Exporting to jay...")
df = df_distances.reset_index()
DT = dt.Frame(df)
DT.to_jay(str(data_path / "DISTANCEPARCELLED.jay"))
print("Done!")

# %%
