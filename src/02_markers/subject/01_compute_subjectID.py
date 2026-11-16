# %%
import numpy as np
import pandas as pd
from pathlib import Path
import datatable as dt

data_path = Path("/data/project/mb_decoder/data/bids/mb_decoder/derivatives")
events_path = data_path / "events"
out_path = data_path / "features"
out_path.mkdir(parents=True, exist_ok=True)

events = pd.read_csv(events_path / "all_events.csv")

# %%
# Subject identity as one-hot columns (one 0/1 column per subject, e.g.
# sub_019), the same coding as --confounds subject in 01_train.py. A single
# column with the subject string (or 1, 2, 3...) can't be used by the models:
# subject is nominal, not ordinal. The loader renames them to SUBJECT_sub_019.
subject_dummies = pd.get_dummies(
    events["subject"].str.replace("-", "_"), dtype=float
)
events = pd.concat([events, subject_dummies], axis=1)
df = events.set_index(['subject', 'timepoint'])
# It is ok this feature will be longer than other feature.jay because
# I am not filtering by brain data( but window start and end will filter 
# in the same way.

# Export to .jay
print("Exporting to jay...")
df = df.reset_index()
DT = dt.Frame(df)
DT.to_jay(str(out_path / f"SUBJECT.jay"))
print("Done!")

