#!/bin/bash
# Usage: bash 4_pick_bad_epochs.sh DB_PATH [--subject sub-001 sub-003 ...]
# Without --subject, all subjects are processed (already cleaned ones are
# skipped). With --subject, the given subjects are always reopened (--redo),
# with their previous bad epochs already marked: only add the new ones.
# After changing the epochs of a subject, refit its ICA:
#   python 5_run_ica.py --redo sub-XXX:TASK   (then steps 6, 7 and 8)

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
EEG_CLEANER_PATH=$SCRIPT_DIR/../external/eeg_cleaner

if [ $# -lt 1 ]; then
    echo "Missing argument: path to database"
    exit -1
fi
DERIV_PATH="${1}/derivatives/eeg_cleaner"
shift

SUBJECTS=()
if [ "$1" == "--subject" ] || [ "$1" == "-s" ]; then
    shift
    SUBJECTS=("$@")
fi

export PYTHONPATH="${EEG_CLEANER_PATH}:${PYTHONPATH}"
if [ ${#SUBJECTS[@]} -eq 0 ]; then
    python "${EEG_CLEANER_PATH}/scripts/2_clean_epochs.py" --path "${DERIV_PATH}" --pca 10
else
    for sub in "${SUBJECTS[@]}"; do
        [[ $sub == sub-* ]] || sub="sub-${sub}"
        echo "Processing ${sub}"
        python "${EEG_CLEANER_PATH}/scripts/2_clean_epochs.py" --path "${DERIV_PATH}" --pca 10 \
            --pattern "${sub}/**/eeg/**/*eeg_epo.fif" --redo
    done
fi
