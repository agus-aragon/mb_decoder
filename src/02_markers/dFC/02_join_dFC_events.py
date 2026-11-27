#%%
# Join the sliding window FC (01_compute_dFC*.yaml) with the events, like
# 02_join_IPC_events.py. Outputs (in derivatives/features):
#   - dFC20{marker}.jay: one FC per TR, window = the 20 s ending at that TR
#   - dFC15static{marker}.jay: one FC per trial, the 15 s window ending at
#     the last TR before the probe (-15 to 0 s). Use it with a --window that
#     includes 0 (e.g. -10 0): there is a single TR per trial.
# Run as: python 02_join_dFC_events.py --data <derivatives> [--marker noLowOrder]
import numpy as np
import pandas as pd
from pathlib import Path
from junifer.storage import HDF5FeatureStorage
import re
import datatable as dt
from argparse import ArgumentParser


def extract_network(region):
    # Schaefer-style: take only the first segment after hemi prefix as network
    m = re.match(r"^(LH|RH)_([A-Za-z]+)_", region)
    if m:
        return m.group(2)  # e.g. "Default", "DorsAttn", "Vis"

    # Tian-style: HIP-rh, pTHA-lh
    m = re.match(r"^[A-Za-z]+-(rh|lh)$", region)
    if m:
        return "Subcortex"

    raise ValueError(f"Unrecognized region pattern: {region}")

def new_name(col):
    a, b = col.split("~")
    net_a = extract_network(a)
    net_b = extract_network(b)

    if net_a == net_b:
        label = net_a.upper()
    else:
        label = f"INTERNETWORK_{net_a}_{net_b}"

    return f"{label}_{a}~{b}"

parser = ArgumentParser(description="Join dFC with events.")

parser.add_argument(
    "--data",
    metavar="project_path",
    type=Path,
    help="Path to data",
    required=True,
)

valid_markers = ['noLowOrder', None]
parser.add_argument(
    "--marker",
    metavar="marker",
    type=str,
    choices=valid_markers,
    help="Subtype of dFC marker (folder)",
    required=False,
    default=None,
)

args = parser.parse_args()
marker = args.marker if args.marker else ""
data_path = args.data #Path("/data/project/mb_decoder/data/bids/mb_decoder/derivatives")
dfc_path = data_path / "junifer" / f"dFC{marker}"
events_path = data_path / "events"
out_path_events = data_path / "features"
out_path_events.mkdir(parents=True, exist_ok=True)

print(f"Path: {dfc_path}")
file_name = "dFC_all.hdf5" if marker == "" else f"dFC{marker}.hdf5"
dFC_file = HDF5FeatureStorage(uri=dfc_path / file_name)

events = pd.read_csv(events_path / "all_events.csv")
events = events.set_index(['subject', 'timepoint'])


def organize(feature_name):
    """Read one marker, keep task-ES and the upper triangle, rename, join."""
    print(f"Loading {feature_name}...")
    dFC_all = dFC_file.read_df(feature_name)

    # Keep only task-ES
    print("Selecting task-ES dFC...")
    dFC = dFC_all.xs("ES", level="task")

    # Keep only triangular matrix, without the diagonal (always 1)
    print("Keeping only triangular matrix...")
    seen = set()
    keep_cols = []
    for col in dFC.columns:
        a, b = col.split("~")
        key = tuple(sorted([a, b]))
        if a != b and key not in seen:
            seen.add(key)
            keep_cols.append(col)
    dFC = dFC[keep_cols]

    # Rename variables
    print("Renaming columns...")
    dFC.columns = [new_name(c) for c in dFC.columns]

    # The first TRs of each run have no full window (NaN)
    no_window = dFC.isna().all(axis=1)
    print(f"Dropping {no_window.sum()} TRs without a full window")
    dFC = dFC[~no_window]

    # Join events with dFC
    print("Joining dFC with events ...")
    df = dFC.join(events, how='inner')
    # Timepoints excluded (outside the inner joint):
        # (1) first times from 0 to 8 (until task starts)
        # (2) Event last timepoints calculated heuristically (stop recording)
    return df


def export(df, out_name):
    print(f"Exporting to {out_name}.jay...")
    df = df.reset_index()
    DT = dt.Frame(df)
    DT.to_jay(str(out_path_events / f"{out_name}.jay"))


# %% 20 s windows, one FC per TR
# junifer stores features as {datatype}_{marker name}_{marker output}
df20 = organize("BOLD_dFC20_Schaefer_fc")
export(df20, f"dFC20{marker}")
del df20

# %% 15 s windows: one FC per trial, the window ending at the probe
df15 = organize("BOLD_dFC15_Schaefer_fc")
before_probe = df15[df15["seconds_to_probe"] <= 0]
last_tr = before_probe.groupby(["subject", "n_trial"])["seconds_to_probe"].idxmax()
df15 = df15.loc[last_tr.values]
print(
    f"Static 15 s FC: {len(df15)} trials, last TR at "
    f"{df15['seconds_to_probe'].min():.2f} to "
    f"{df15['seconds_to_probe'].max():.2f} s before the probe"
)
export(df15, f"dFC15static{marker}")
print("Done!")
