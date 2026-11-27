#%%
# LEiDA (Cabral et al., 2017) on the IPC computed with junifer: leading
# eigenvector of the phase coherence matrix of each TR, with pyleida
# (pip install pyleida). Task ES only.
#
# Input:  junifer/{ipc}/element_*_ES_*.hdf5   (one N x N matrix per TR)
# Output: junifer/LEiDA{variant}.jay, one row per TR, one column per region
#         (e.g. IPCnoLowOrdernoGSR -> LEiDAnoLowOrdernoGSR.jay)
#
import numpy as np
import pandas as pd
from pathlib import Path
from junifer.storage import HDF5FeatureStorage
from pyleida.signal_tools import get_eigenvectors
import datatable as dt
from argparse import ArgumentParser

data_path = Path("/data/project/mb_decoder/data/bids/mb_decoder/derivatives")
ipc = "IPC"  # default IPC variant
ipc_path = data_path / "junifer" / ipc
out_name = "LEIDA" + ipc.removeprefix("IPC")
out_path = ipc_path.parent # junifer folder as markers folder
out_path.mkdir(parents=True, exist_ok=True)

files = sorted(ipc_path.glob("element_*_ES_*.hdf5"))
print(f"{len(files)} subjects in {ipc_path}")

# %%
leida = []
for file in files:
    # One row per TR, columns 'a~b' of the full N x N matrix
    ipc = HDF5FeatureStorage(uri=file).read_df("BOLD_IPC_Schaefer_fc")
    ipc = ipc.xs("ES", level="task").sort_index(level="timepoint")
    # As in LEiDA: drop the first and last TR (edge effects of Hilbert)
    ipc = ipc.iloc[1:-1]

    n_rois = int(np.sqrt(ipc.shape[1]))
    regions = [c.split("~")[1] for c in ipc.columns[:n_rois]]

    # pyleida wants (N_rois, N_rois, N_TRs)
    matrices = ipc.to_numpy().reshape(-1, n_rois, n_rois).transpose(1, 2, 0)
    eigenvectors = get_eigenvectors(matrices, n=1)  # (N_TRs, N_rois)

    leida.append(pd.DataFrame(eigenvectors, index=ipc.index, columns=regions))
    print(f"  {file.name}: {eigenvectors.shape}")

leida = pd.concat(leida).reset_index()
dt.Frame(leida).to_jay(str(out_path / f"{out_name}.jay"))
print(f"Saved {out_path / out_name}.jay")
