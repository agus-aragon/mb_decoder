
# %% Initialization
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import normalize
import datatable as dt

window_start = -10
window_end = 0
data_path = Path(
    "/data/project/mb_decoder/data/bids/mb_decoder/derivatives/features/"
)

df = dt.fread(data_path / f"DISTANCES.jay")
df = df.to_pandas().set_index(["subject", "timepoint"])
# Define length of events based on pre-defined window

window_mask = (df["seconds_to_probe"] >= window_start) & (
    df["seconds_to_probe"] <= window_end
)
df = df[window_mask]

# Define target based on the target categories
target_labels = []
target_labels.append("Blank")
target_labels.append("Sensation")
target_labels.append("Thought")

# Filter the dataframe to only include the target labels
df = df[df["response_prompt"].isin(target_labels)]

# Log info
counts = df.groupby(["subject", "n_trial"]).size()
 #%%
# Aggregate TRs of the trial into 1 value (if specified)
if aggregate == "trial":
    keys = ["subject", "n_trial"]
 
    feature_cols = [c for c in df.columns if c not in TASK_COLS]
    first_cols = [
        c
        for c in TASK_COLS
        if c in df.columns and c not in ("n_trial", "seconds_to_probe")
    ]
    n_trs = len(df)
    grouped = df.groupby(keys)
    df_agg = grouped[feature_cols].mean().join(grouped[first_cols].first())

    df = df_agg.reset_index("n_trial")
    logger.info(
        f"Aggregated per trial: {n_trs} TRs -> {len(df)} samples "
        f"({df.index.nunique()} subjects)"
    )


target1_freq = df["response_prompt"].value_counts()[pos_labels]
target0_freq = df["response_prompt"].value_counts().sum() - target1_freq
=