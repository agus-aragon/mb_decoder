#%%
# Join the BOLD time series with the events, one output file per marker:
#   - BOLD.jay:        Schaefer100x7 + Tian parcels (01_compute_BOLD_parcels.yaml)
#   - BOLDspheres.jay: 42 spheres of Demertzi et al., 2019
#                      (01_compute_BOLD_spheres.yaml)
import numpy as np
import pandas as pd
from pathlib import Path
from junifer.storage import HDF5FeatureStorage
import re
import datatable as dt
from argparse import ArgumentParser

def add_network_prefix(label):
    # Tian subcortical labels (e.g. HIP-rh) are all one network. SUBCORTEX,
    # as in the IPC features (02_join_IPC_events.py)
    if re.search(r"-(lh|rh)$", label):
        return f"SUBCORTEX_{label}"
    # Schaefer labels are {hemisphere}_{network}_..., e.g. LH_Default_PFC_1.
    # The sphere labels follow the same style with hemisphere LH, RH or M
    # (midline), e.g. M_Default_PCC (see demertzi2019_spheres.py)
    network = label.split("_")[1]
    return f"{network.upper()}_{label}"

# parser = ArgumentParser(description="Join BOLD with events.")

# parser.add_argument(
#     "--data",
#     metavar="project_path",
#     type=Path,
#     help="Path to data",
#     required=True,
# )

# args = parser.parse_args()
data_path = Path("/data/project/mb_decoder/data/bids/mb_decoder/derivatives")#args.data #
junifer_path = data_path / "junifer"
events_path = data_path / "events"
out_path_events = data_path / "features"
out_path_events.mkdir(parents=True, exist_ok=True)

events = pd.read_csv(events_path / "all_events.csv")
events = events.set_index(['subject', 'timepoint'])

# (output name, junifer folder, HDF5 file, feature name in the HDF5)
# junifer stores features as {datatype}_{marker name}_{marker output}
bold_markers = [
    ("BOLD", "BOLD", "BOLD_all.hdf5", "BOLD_BOLD_Schaefer_aggregation"),
    (
        "BOLDspheres",
        "BOLDspheres",
        "BOLD_spheres.hdf5",
        "BOLD_BOLD_Demertzi2019_aggregation",
    ),
]

# %% Load data
for out_name, folder, hdf5_name, feature_name in bold_markers:
    bold_path = junifer_path / folder
    print(f"Loading {out_name} marker from {bold_path}...")
    BOLD_file = HDF5FeatureStorage(uri=bold_path / hdf5_name)
    BOLD_all = BOLD_file.read_df(feature_name)

    ### Organize BOLD

    # Keep only task-ES
    print(f"Selecting task-ES {out_name}...")
    BOLD = BOLD_all.xs("ES", level="task")

    # Rename variables
    print("Renaming columns...")
    BOLD.columns = [add_network_prefix(c) for c in BOLD.columns]

    # Regions without any voxel in the grey-matter mask are all NaN
    empty = BOLD.columns[BOLD.isna().all()].tolist()
    if empty:
        print(f"WARNING: regions with no data (outside the mask?): {empty}")

    # Join events with BOLD
    print(f"Joining {out_name} with events ...")
    df = BOLD.join(events, how='inner')
    # Timepoints excluded (outside the inner joint):
        # (1) BOLD first times from 0 to 8 (until task starts)
        # (2) Event last timepoints calculated heuristically (stop recording)

    # Export to .jay
    print("Exporting to jay...")
    df = df.reset_index()
    DT = dt.Frame(df)
    DT.to_jay(str(out_path_events / f"{out_name}.jay"))
print("Done!")
