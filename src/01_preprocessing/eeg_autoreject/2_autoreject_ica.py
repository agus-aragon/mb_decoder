"""Autoreject pipeline, step 2: find bad data with autoreject, fit the ICA.

Per recording (derivatives/eeg_autoreject/**/*_desc-fmriCleanAR_eeg_epo.fif):
1. autoreject (local) learns a rejection threshold per channel with
   cross-validation. In each 2-s epoch it marks the channels over their
   threshold; epochs with too many bad channels are marked for dropping.
2. Channels bad in more than GLOBAL_BAD_FRAC of the epochs are marked bad for
   the whole recording (they are interpolated at the end, step 5).
3. The ICA is fitted on the epochs autoreject kept (no interpolated data),
   with the same settings as the manual pipeline (5_run_ica.py), including
   the re-fit when a top component is dominated by 1-2 epochs.
4. The kept epochs and the bad channels are written to eeg_cleaner.json, so
   the eeg_cleaner ICA report tool works on this folder (steps 3 and 4).

Usage: python 2_autoreject_ica.py [sub-001 ...] [--task rest] [--redo]
           [--n-jobs 4] [--db-path DB]
Without subjects, every recording without an ICA file is processed. --redo
refits recordings that already have one (and clears their component
selection).
"""

import argparse
import sys
from pathlib import Path

import mne
import numpy as np

current_dir = Path(__file__).resolve().parent
sys.path.append(str(current_dir.parent))  # common.py
sys.path.append(str(current_dir.parent.parent / "external" / "eeg_cleaner"))
import cleaner  # noqa: E402
from autoreject import AutoReject  # noqa: E402
from common import _find_outlier_epochs  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("subjects", nargs="*", help="e.g. sub-005 or 005")
parser.add_argument("--task", default="*", help="e.g. rest or ES")
parser.add_argument("--redo", action="store_true")
parser.add_argument("--n-jobs", type=int, default=4)
parser.add_argument(
    "--db-path", default="/data/project/mb_decoder/data/bids/mb_decoder"
)
args = parser.parse_args()

deriv_path = Path(args.db_path) / "derivatives" / "eeg_autoreject"

# autoreject grid. n_interpolate: max. number of bad channels interpolated in
# an epoch (more -> the epoch is dropped). 128 channels, artifacts in chains
# of ~8 neighbouring channels, so up to 16-32 is allowed; the value is chosen
# by cross-validation.
N_INTERPOLATE = [1, 4, 8, 16, 32]
CONSENSUS = np.linspace(0, 1, 11)
AR_CV = 5
# Channel bad (marked or interpolated) in more than this fraction of the
# epochs -> bad for the whole recording
GLOBAL_BAD_FRAC = 0.5

# Same as 5_run_ica.py
N_CHECK = 10
OUTLIER_THRESHOLD = 20
MAX_OUTLIER_EPOCHS = 2


def make_ica():
    return mne.preprocessing.ICA(
        n_components=0.9999,
        max_iter="auto",
        method="picard",
        fit_params=dict(ortho=False, extended=True),
        random_state=42,
    )


def outlier_epochs(ica, epochs):
    """Positions of epochs dominating a top component (as 5_run_ica.py)."""
    found = {}
    for c, pos, orig, ratio in _find_outlier_epochs(
        ica, epochs, comps=range(min(N_CHECK, ica.n_components_)),
        threshold=OUTLIER_THRESHOLD, n_top=MAX_OUTLIER_EPOCHS + 1,
    ):
        found.setdefault(c, []).append((pos, orig, ratio))
    for c, items in found.items():
        desc = ", ".join(f"original {o} ({r:.0f}x)" for _, o, r in items)
        print(f"    ICA{c:03d}: {desc}")
    return sorted(
        {pos for items in found.values() if len(items) <= MAX_OUTLIER_EPOCHS
         for pos, _, _ in items}
    )


def epochs_fnames():
    pattern = f"_task-{args.task}_*_eeg_epo.fif"
    if not args.subjects:
        return sorted(deriv_path.glob(f"**/*{pattern}"))
    fnames = []
    for sub in args.subjects:
        sub = sub if sub.startswith("sub-") else f"sub-{sub}"
        found = sorted(deriv_path.glob(f"{sub}/eeg/{sub}{pattern}"))
        if not found:
            print(f"No epochs files found for {sub} task={args.task}")
        fnames.extend(found)
    return fnames


for epochs_fname in epochs_fnames():
    ica_fname = epochs_fname.with_name(
        epochs_fname.name.replace("_epo.fif", "_epo-ica.fif")
    )
    if ica_fname.exists() and not args.redo:
        print(f"Skipping {epochs_fname.name}: ICA exists (use --redo)")
        continue
    print(f"Processing {epochs_fname.name}")
    epochs = mne.read_epochs(epochs_fname, preload=True)
    epochs.info["bads"] = []  # independent of the manual bad channels

    # 1) autoreject
    picks = mne.pick_types(epochs.info, eeg=True, exclude=[])
    ar = AutoReject(
        n_interpolate=N_INTERPOLATE, consensus=CONSENSUS, cv=AR_CV,
        picks=picks, random_state=42, n_jobs=args.n_jobs, verbose=False,
    )
    ar.fit(epochs)
    reject_log = ar.get_reject_log(epochs)
    reject_log.save(
        epochs_fname.with_name(
            epochs_fname.name.replace("_epo.fif", "_epo-ar1-log.npz")
        ),
        overwrite=True,
    )

    # 2) channels bad in most epochs -> bad for the whole recording
    labels = np.nan_to_num(reject_log.labels[:, picks])  # 1 bad, 2 interp.
    frac_bad = (labels > 0).mean(axis=0)
    ch_names = [epochs.ch_names[p] for p in picks]
    global_bads = [
        ch for ch, frac in zip(ch_names, frac_bad) if frac > GLOBAL_BAD_FRAC
    ]
    n_interp = (labels == 2).sum(axis=1)
    print(
        f"  autoreject: n_interpolate={ar.n_interpolate_['eeg']}, "
        f"consensus={ar.consensus_['eeg']:.1f} | "
        f"{reject_log.bad_epochs.sum()} / {len(epochs)} epochs dropped | "
        f"interpolated channels per kept epoch: mean "
        f"{n_interp[~reject_log.bad_epochs].mean():.1f} | "
        f"bad for the whole recording: {global_bads}"
    )
    epochs.info["bads"] = global_bads
    epochs.drop(np.where(reject_log.bad_epochs)[0], reason="USER")

    # 3) ICA on the kept epochs (no interpolated data), as 5_run_ica.py
    ica_picks = mne.pick_types(epochs.info, eeg=True, exclude="bads")
    ica = make_ica()
    ica.fit(epochs, picks=ica_picks)
    for _ in range(3):  # at most 3 re-fits
        to_drop = outlier_epochs(ica, epochs)
        if not to_drop:
            break
        epochs.drop(to_drop, reason="Inspection")
        ica = make_ica()
        ica.fit(epochs, picks=ica_picks)
    ica.save(ica_fname, overwrite=True)

    # 4) kept epochs + bad channels -> eeg_cleaner.json (for the ICA report)
    cleaner.update_log(epochs_fname, epochs)
    logs = cleaner.read_log(epochs_fname)
    if epochs_fname.name in logs["icas"]:
        del logs["icas"][epochs_fname.name]
        cleaner.save_log(epochs_fname, logs)
        print("  old component selection removed: redo steps 3 and 4")
