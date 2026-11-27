# %%
# Join the LEiDA eigenvectors (01_compute_LEiDA.py) with the events.
# Columns renamed {NETWORK}_{region}, as in BOLD.jay.
#
# Input:  leida/LEiDA{variant}.jay
# Output: features/LEiDA{variant}.jay
#
# Run: python 02_join_LEiDA_events.py --leida LEiDAnoLowOrdernoGSR
import re
import pandas as pd
from pathlib import Path
import datatable as dt
from argparse import ArgumentParser


def add_network_prefix(label):
    # Tian (e.g. HIP-rh) -> SUBCORTEX; Schaefer (LH_Default_PFC_1) -> DEFAULT
    if re.search(r"-(lh|rh)$", label):
        return f"SUBCORTEX_{label}"
    return f"{label.split('_')[1].upper()}_{label}"

# %%

data_path = Path("/data/project/mb_decoder/data/bids/mb_decoder/derivatives")
marker = "LEIDA"
leida = dt.fread(data_path / "junifer" / f"{marker}.jay").to_pandas()
leida = leida.set_index(["subject", "timepoint"])
leida.columns = [add_network_prefix(c) for c in leida.columns]

events = pd.read_csv(data_path / "events" / "all_events.csv")
events = events.set_index(["subject", "timepoint"])

df = leida.join(events, how="inner")

out_path = data_path / "features"
dt.Frame(df.reset_index()).to_jay(str(out_path / f"{marker}.jay"))
print(f"Saved {out_path / marker}.jay: {df.shape}")

# %%
