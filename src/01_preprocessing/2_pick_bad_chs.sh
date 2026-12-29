#!/bin/bash
# Usage: bash 2_pick_bad_chs.sh DB_PATH [--subject sub-001 sub-003 ...]
# Without --subject, all subjects are processed (already cleaned ones are
# skipped). With --subject, the given subjects are always reopened (--redo),
# with their previous bad channels already marked.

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
    python "${EEG_CLEANER_PATH}/scripts/1_clean_raw.py" --path "${DERIV_PATH}"
else
    for sub in "${SUBJECTS[@]}"; do
        [[ $sub == sub-* ]] || sub="sub-${sub}"
        echo "Processing ${sub}"
        python "${EEG_CLEANER_PATH}/scripts/1_clean_raw.py" --path "${DERIV_PATH}" \
            --pattern "${sub}/**/eeg/**/*eeg.fif" --redo
    done
fi
