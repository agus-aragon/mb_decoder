#%%
import numpy as np
import pandas as pd
from pathlib import Path
from junifer.storage import HDF5FeatureStorage
import re
import datatable as dt
from argparse import ArgumentParser

def add_network_prefix(label):
    # Tian subcortical labels (e.g. HIP-rh) are all one network
    if re.search(r"-(lh|rh)$", label):
        return f"SUBCORTICAL_{label}"
    # Schaefer labels are {hemisphere}_{network}_..., e.g. LH_Default_PFC_1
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
bold_path = data_path / "junifer" / "BOLD"
events_path = data_path / "events"
out_path_events = data_path / "features"
out_path_events.mkdir(parents=True, exist_ok=True)

print(f"Path: {bold_path}")

# %% Load data
print("Loading BOLD marker...")

BOLD_file = HDF5FeatureStorage(uri=bold_path/f"BOLD_all.hdf5")
# junifer stores features as {datatype}_{marker name}_{marker output}
BOLD_all = BOLD_file.read_df("BOLD_BOLD_Schaefer_aggregation")

events = pd.read_csv(events_path / "all_events.csv")
events = events.set_index(['subject', 'timepoint'])

### Organize BOLD

# Keep only task-ES
print(f"Selecting task-ES BOLD...")
BOLD = BOLD_all.xs("ES", level="task")

# Rename variables
print("Renaming columns...")
BOLD.columns = [add_network_prefix(c) for c in BOLD.columns]

# Join events with BOLd
print("Joining BOLD with events ...")
df = BOLD.join(events, how='inner') 
# Timepoints excluded (outside the inner joint): 
    # (1) BOLD first times from 0 to 8 (until task starts)
    # (2) Event last timepoints calculated heuristically (stop recording)

# Export to .jay
print("Exporting to jay...")
df = df.reset_index()
DT = dt.Frame(df)
DT.to_jay(str(out_path_events / "BOLD.jay"))
print("Done!")
