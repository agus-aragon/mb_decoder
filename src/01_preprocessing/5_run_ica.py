# %%
from pathlib import Path
import sys

current_dir = Path(__file__).resolve().parent
external_path = current_dir.parent / "external" / "eeg_cleaner"
if str(external_path) not in sys.path:
    sys.path.append(str(external_path))
import cleaner
import mne
from common import _find_outlier_epochs
import argparse


parser = argparse.ArgumentParser()
parser.add_argument("--redo", nargs="+", default=[], metavar="SUB:TASK")
args, _ = parser.parse_known_args()
redo = {s if s.startswith("sub-") else f"sub-{s}" for s in args.redo}

n_check = 10
outlier_threshold = 20
max_outlier_epochs = 2


def find_outlier_epochs(ica, epochs):
    """Report positions of epochs dominating a top component."""
    outliers = _find_outlier_epochs(
        ica,
        epochs,
        comps=range(n_check),
        threshold=outlier_threshold,
        n_top=max_outlier_epochs + 1,
    )
    by_comp = {}
    for c, pos, orig, ratio in outliers:
        by_comp.setdefault(c, []).append((pos, orig, ratio))
    for c, found in by_comp.items():
        desc = ", ".join(f"original {o} ({r:.0f}x)" for _, o, r in found)
        print(f"    ICA{c:03d}: {desc}")

    return sorted(
        {
            pos
            for found in by_comp.values()
            if len(found) <= max_outlier_epochs
            for pos, _, _ in found
        }
    )


# %%

db_path = Path("/data/project/mb_decoder/data/bids/mb_decoder")
deriv_path = db_path / "derivatives" / "eeg_cleaner"


# Without --redo: every recording whose components are not selected yet.
# With --redo sub-XXX:TASK ...: only those recordings (refit even if their
# components were already selected).
for epochs_fname in deriv_path.glob("**/*_eeg_epo.fif"):
    task = epochs_fname.name.split("_")[1].replace("task-", "")
    subject = epochs_fname.name.split("_")[0]
    if redo and f"{subject}:{task}" not in redo:
        continue
    selected = epochs_fname.name in cleaner.read_log(epochs_fname)["icas"]
    if selected and not redo:
        print(
            f"Skipping {subject} {task}: components already selected "
            f"(use --redo {subject}:{task})"
        )
        continue

    print(f"Processing {subject} {task}")
    epochs = mne.read_epochs(epochs_fname)
    cleaner.reject(epochs_fname, epochs, required=True)

    picks = mne.pick_types(
        epochs.info, meg=False, eeg=True, eog=False, stim=False, exclude="bads"
    )
    ica = mne.preprocessing.ICA(
        n_components=0.9999,
        max_iter="auto",
        method="picard",
        fit_params=dict(ortho=False, extended=True),
        verbose=True,
        random_state=42,
    )
    ica.fit(epochs, picks=picks, verbose=True)

    print(f"{subject} {task}: checking top {n_check} components")
    for _ in range(3):  # at most 3 re-fits
        to_drop = find_outlier_epochs(ica, epochs)
        if not to_drop:
            break
        epochs.drop(to_drop, reason="Inspection")
        cleaner.update_log(epochs_fname, epochs)
        ica = mne.preprocessing.ICA(
            n_components=0.9999,
            max_iter="auto",
            method="picard",
            fit_params=dict(ortho=False, extended=True),
            verbose=True,
            random_state=42,
        )
        ica.fit(epochs, picks=picks, verbose=True)

    ica_fname = epochs_fname.name.replace("_epo.fif", "_epo-ica.fif")
    ica.save(epochs_fname.parent / ica_fname, overwrite=True)
    if selected:
        # re-read: update_log above may have changed the selection
        logs = cleaner.read_log(epochs_fname)
        del logs["icas"][epochs_fname.name]
        cleaner.save_log(epochs_fname, logs)
        print(f"{subject} {task}: old component selection removed, "
              "redo step 6 (--redo) and 7")
