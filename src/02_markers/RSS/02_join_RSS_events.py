#%%
# Join the RSS of the edge time series (01_compute_RSS.yaml) with the events.
# Output: derivatives/features/RSS.jay (one column: root_sum_of_squares_ets)
import numpy as np
import pandas as pd
from pathlib import Path
from junifer.storage import HDF5FeatureStorage
import datatable as dt

data_path = Path("/data/project/mb_decoder/data/bids/mb_decoder/derivatives")
rss_path = data_path / "junifer" / "RSS"
events_path = data_path / "events"
out_path_events = data_path / "features"
out_path_events.mkdir(parents=True, exist_ok=True)

print(f"Path: {rss_path}")

# %% Load data
print("Loading RSS marker...")
RSS_file = HDF5FeatureStorage(uri=rss_path / "RSS_all.hdf5")
# junifer stores features as {datatype}_{marker name}_{marker output}
RSS_all = RSS_file.read_df("BOLD_RSS_Schaefer_rss_ets")

events = pd.read_csv(events_path / "all_events.csv")
events = events.set_index(['subject', 'timepoint'])

# Keep only task-ES
print("Selecting task-ES RSS...")
RSS = RSS_all.xs("ES", level="task")

# Join events with RSS
print("Joining RSS with events ...")
df = RSS.join(events, how='inner')
# Timepoints excluded (outside the inner joint):
    # (1) RSS first times from 0 to 8 (until task starts)
    # (2) Event last timepoints calculated heuristically (stop recording)

# Export to .jay
print("Exporting to jay...")
df = df.reset_index()
DT = dt.Frame(df)
DT.to_jay(str(out_path_events / "RSS.jay"))
print("Done!")
