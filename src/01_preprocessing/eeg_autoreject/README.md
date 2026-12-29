# Autoreject pipeline

A second EEG cleaning, next to the manual one (`../2_pick_bad_chs.sh` ...
`../8_apply_ica.py`). Instead of removing whole channels or whole epochs by
hand, [autoreject](https://autoreject.github.io) marks a channel as bad only
in the 2-s epochs where it is bad and interpolates it there, keeping it in the
rest of the recording. Epochs with too many bad channels are dropped.

Everything is saved in `derivatives/eeg_autoreject` with `desc-fmriCleanAR`
in the file names, so it never mixes with the manual pipeline
(`derivatives/eeg_cleaner`, `desc-fmriClean`).

Needs `autoreject` in the environment: `pip install autoreject`.

| Step | What | Manual? |
|---|---|---|
| `../1_convert_to_fif.py` | shared with the manual pipeline | no |
| `1_cut_epochs.sh DB` | same epochs as `../3_cut_epochs.py`, without the manual bad channels | no |
| `2_autoreject_ica.py` | autoreject finds the bad data; ICA fitted on the clean epochs | no (slow: run in batch) |
| `3_create_ica_report.sh DB` | ICA reports, choose the components in the browser, then `../sync_ica_json.sh -a` locally | **yes** |
| `4_extract_ica_json.sh DB` | read the selections | no |
| `5_apply_ica_autoreject.py` | apply the ICA, autoreject again (repair / drop), average reference, interpolate the bad channels | no (slow) |

Output: `*_desc-fmriCleanAR_eeg_ica-cleaned_epo.fif`, plus the autoreject logs
`*_epo-ar1-log.npz` (before ICA) and `*_epo-ar2-log.npz` (after ICA), which
can be read with `autoreject.read_reject_log` (e.g. to plot which channels
were interpolated in which epochs).

All the Python steps take subjects (`sub-005` or `005`), `--task` and
`--n-jobs`; step 2 also `--redo`.
