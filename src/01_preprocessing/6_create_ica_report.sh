#!/bin/bash
# Usage: bash 6_create_ica_report.sh DB_PATH [--subject sub-001 sub-003 ...]
# Without --subject, all subjects are processed.

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
EEG_CLEANER_PATH=$SCRIPT_DIR/../external/eeg_cleaner

if [ $# -lt 1 ]; then
    echo "Missing argument: path to database"
    exit -1
fi
# EEG_DERIV: derivatives folder (default eeg_cleaner; eeg_autoreject for the
# autoreject pipeline, see eeg_autoreject/)
DERIV_PATH="${1}/derivatives/${EEG_DERIV:-eeg_cleaner}"
shift

SUBJECTS=()
if [ "$1" == "--subject" ] || [ "$1" == "-s" ]; then
    shift
    SUBJECTS=("$@")
fi

export PYTHONPATH="${EEG_CLEANER_PATH}:${PYTHONPATH}"
if [ ${#SUBJECTS[@]} -eq 0 ]; then
    python "${EEG_CLEANER_PATH}/scripts/3_clean_ica.py" --path "${DERIV_PATH}" --ncomps 20
else
    for sub in "${SUBJECTS[@]}"; do
        [[ $sub == sub-* ]] || sub="sub-${sub}"
        echo "Processing ${sub}"
        python "${EEG_CLEANER_PATH}/scripts/3_clean_ica.py" --path "${DERIV_PATH}" --ncomps 20 \
            --pattern "${sub}/**/eeg/**/*eeg_epo.fif"
    done
fi
