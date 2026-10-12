import sys
from argparse import ArgumentParser
from copy import deepcopy

import mne
import numpy as np


def _get_epochs_fnames(deriv_path):
    """Epochs files to process, optionally restricted from the command line.

    Usage: python script.py [sub-005 ...] [--task rest]
    Without arguments (or when run in a notebook/interactive window), all
    subjects and tasks are processed.
    """
    subjects, task = [], "*"
    if "ipykernel" not in sys.modules:
        parser = ArgumentParser()
        parser.add_argument("subjects", nargs="*", help="e.g. sub-005 or 005")
        parser.add_argument("--task", default="*", help="e.g. rest or ES")
        args = parser.parse_args()
        subjects = [s if s.startswith("sub-") else f"sub-{s}" for s in args.subjects]
        task = args.task

    if not subjects:
        return sorted(deriv_path.glob(f"**/*_task-{task}_*_eeg_epo.fif"))
    fnames = []
    for sub in subjects:
        found = sorted(deriv_path.glob(f"{sub}/eeg/{sub}_task-{task}_*_eeg_epo.fif"))
        if not found:
            print(f"No epochs files found for {sub} task={task}")
        fnames.extend(found)
    return fnames


def _find_outlier_epochs(ica, epochs, comps=None, threshold=20, n_top=1):
    """Epochs whose variance in an ICA component is >threshold x median.

    Returns a list of (comp, report_pos, original_idx, ratio), where
    report_pos is the position in `epochs` (x-axis of the ICA report) and
    original_idx is the index used in the eeg_cleaner.json selection.
    With threshold=0 the n_top epochs of each component are returned.
    """
    var = ica.get_sources(epochs).get_data().var(axis=2)  # (epochs, comps)
    rel = var / np.median(var, axis=0)
    if comps is None:
        comps = range(ica.n_components_)
    out = []
    for c in comps:
        for pos in np.argsort(rel[:, c])[::-1][:n_top]:
            if rel[pos, c] >= threshold:
                out.append((c, int(pos), int(epochs.selection[pos]),
                            float(rel[pos, c])))
    return out


def _bp_filter(raw, params=None, n_jobs=1):
    if params is None:
        params = {}
    lpass = params.get("lpass", 45.0)
    hpass = params.get("hpass", 0.5)
    picks = mne.pick_types(raw.info, eeg=True, meg=False, ecg=False, exclude=[])
    _filter_params = dict(method="fir")
    filter_params = [
        dict(l_freq=hpass, h_freq=None),
        dict(l_freq=None, h_freq=lpass),
    ]

    for fp in filter_params:
        _filter_params2 = deepcopy(_filter_params)
        if fp.get("method") == "fft":
            _filter_params2.pop("iir_params")
        if isinstance(fp, dict):
            _filter_params2.update(fp)
        raw.filter(picks=picks, n_jobs=n_jobs, **_filter_params2)

    notches = [50, 100, 150, 200]
    print("Notch filters at {}".format(notches))
    raw.notch_filter(notches, method="fft", n_jobs=n_jobs)

