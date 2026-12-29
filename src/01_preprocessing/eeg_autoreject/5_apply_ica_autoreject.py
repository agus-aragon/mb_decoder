"""Autoreject pipeline, step 5: apply the ICA, then autoreject again.

Per recording with a component selection (step 4):
1. All epochs (also the ones step 2 left out of the ICA fit) get the ICA
   applied, with the components selected in the report removed.
2. autoreject (local) is fitted again on the ICA-cleaned epochs: bad
   channels are interpolated only in the epochs where they are bad, epochs
   with too many bad channels are dropped.
3. Average reference, then the channels bad for the whole recording are
   interpolated (as 8_apply_ica.py).
Saved as *_ica-cleaned_epo.fif (same name as the manual pipeline, in
derivatives/eeg_autoreject) and the autoreject log as *_epo-ar2-log.npz.

Usage: python 5_apply_ica_autoreject.py [sub-001 ...] [--task rest]
           [--n-jobs 4] [--db-path DB]
"""

import argparse
import sys
from pathlib import Path

import mne
import numpy as np

current_dir = Path(__file__).resolve().parent
sys.path.append(str(current_dir.parent.parent / "external" / "eeg_cleaner"))
import cleaner  # noqa: E402
from autoreject import AutoReject  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("subjects", nargs="*", help="e.g. sub-005 or 005")
parser.add_argument("--task", default="*", help="e.g. rest or ES")
parser.add_argument("--n-jobs", type=int, default=4)
parser.add_argument(
    "--db-path", default="/data/project/mb_decoder/data/bids/mb_decoder"
)
args = parser.parse_args()

deriv_path = Path(args.db_path) / "derivatives" / "eeg_autoreject"

# Same grid as step 2
N_INTERPOLATE = [1, 4, 8, 16, 32]
CONSENSUS = np.linspace(0, 1, 11)
AR_CV = 5

pattern = f"_task-{args.task}_*_eeg_epo.fif"
if args.subjects:
    subjects = [s if s.startswith("sub-") else f"sub-{s}" for s in args.subjects]
    fnames = [
        f for s in subjects for f in sorted(deriv_path.glob(f"{s}/eeg/{s}{pattern}"))
    ]
else:
    fnames = sorted(deriv_path.glob(f"**/*{pattern}"))

for epochs_fname in fnames:
    logs = cleaner.read_log(epochs_fname)
    ica_fname = epochs_fname.with_name(
        epochs_fname.name.replace("_epo.fif", "_epo-ica.fif")
    )
    if epochs_fname.name not in logs["icas"]:
        print(f"Skipping {epochs_fname.name}: no component selection yet")
        continue
    print(f"Processing {epochs_fname.name}")

    # 1) ICA on all epochs; bad channels for the whole recording from step 2
    epochs = mne.read_epochs(epochs_fname, preload=True)
    epochs.info["bads"] = logs["epochs"][epochs_fname.name]["bads"]
    ica = mne.preprocessing.read_ica(ica_fname)
    cleaner.reject(epochs_fname, ica, required=True)  # selected components
    print(f"  removing components {ica.exclude}")
    ica.apply(epochs, exclude=ica.exclude)

    # 2) autoreject on the ICA-cleaned epochs (repair / drop)
    picks = mne.pick_types(epochs.info, eeg=True, exclude="bads")
    ar = AutoReject(
        n_interpolate=N_INTERPOLATE, consensus=CONSENSUS, cv=AR_CV,
        picks=picks, random_state=42, n_jobs=args.n_jobs, verbose=False,
    )
    epochs_clean, reject_log = ar.fit_transform(epochs, return_log=True)
    reject_log.save(
        epochs_fname.with_name(
            epochs_fname.name.replace("_epo.fif", "_epo-ar2-log.npz")
        ),
        overwrite=True,
    )
    labels = np.nan_to_num(reject_log.labels[:, picks])
    kept = ~reject_log.bad_epochs
    print(
        f"  autoreject: {reject_log.bad_epochs.sum()} / {len(epochs)} epochs "
        f"dropped | interpolated channels per kept epoch: mean "
        f"{(labels[kept] == 2).sum(axis=1).mean():.1f}"
    )

    # 3) average reference, interpolate the bad channels (as 8_apply_ica.py)
    epochs_clean.set_eeg_reference("average")
    epochs_clean.interpolate_bads(reset_bads=True)
    out_fname = epochs_fname.with_name(
        epochs_fname.name.replace("_eeg_epo.fif", "_eeg_ica-cleaned_epo.fif")
    )
    epochs_clean.save(out_fname, overwrite=True)
    print(f"  saved {out_fname.name}: {len(epochs_clean)} epochs")
