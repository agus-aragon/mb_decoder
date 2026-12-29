#!/bin/bash
# Autoreject pipeline, step 1: cut the epochs.
# Usage: bash 1_cut_epochs.sh DB_PATH
# Runs ../3_cut_epochs.py --autoreject: the same epochs as the manual
# pipeline (from the step-1 files in derivatives/eeg_cleaner), but without
# the manual bad channels, saved in derivatives/eeg_autoreject as
# *_desc-fmriCleanAR_eeg_epo.fif. Needs only step 1 (1_convert_to_fif.py).

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )

if [ $# -lt 1 ]; then
    echo "Missing argument: path to database"
    exit -1
fi

python "${SCRIPT_DIR}/../3_cut_epochs.py" --autoreject --db-path "$1"
